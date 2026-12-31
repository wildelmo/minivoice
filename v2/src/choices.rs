//! Pronunciation selection. Each reader proposes a small CTC beam.
//! Score the union with both readers and the shared spelling ranker, then
//! allow a bounded context vote on disagreements about the two best readings.

use crate::encoder::{encode_char, forward, Word};
use crate::math::{gelu, layer_norm, sigmoid, softmax};
use crate::weights::Weights;
use crate::PHONES;

const WIDTH: usize = 8;
const NEG: f64 = f64::NEG_INFINITY;
type Phones = Vec<usize>;
type Beam = Vec<(Phones, f64)>;

fn log_softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let norm = row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
    for x in row {
        *x = (*x - max) - norm;
    }
}

fn add_log(a: f64, b: f64) -> f64 {
    if a == NEG || b == NEG {
        return a.max(b);
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn greedy(logits: &[f32]) -> Phones {
    let mut out = Vec::new();
    let mut previous = 0;
    for row in logits.chunks_exact(PHONES.len()) {
        let symbol = (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i });
        if symbol != 0 && symbol != previous {
            out.push(symbol);
        }
        previous = symbol;
    }
    out
}

struct Prefix {
    ids: Phones,
    blank: f64,
    phone: f64,
}

impl Prefix {
    fn score(&self) -> f64 {
        add_log(self.blank, self.phone)
    }
}

// Keep insertion order for ties. Reaching an existing prefix via an
// extension and via a repeated phone contributes to the same mass.
fn entry<'a>(beam: &'a mut Vec<Prefix>, ids: &[usize]) -> &'a mut Prefix {
    if let Some(i) = beam.iter().position(|item| item.ids == ids) {
        return &mut beam[i];
    }
    beam.push(Prefix {
        ids: ids.to_vec(),
        blank: NEG,
        phone: NEG,
    });
    beam.last_mut().unwrap()
}

fn prefixes(probs: &[f32]) -> Beam {
    let mut beam = vec![Prefix {
        ids: vec![],
        blank: 0.,
        phone: NEG,
    }];
    let mut next = Vec::new();
    for row in probs.chunks_exact(PHONES.len()) {
        let cutoff = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 + 1e-4_f64.ln();
        for item in &mut beam {
            let total = item.score();
            entry(&mut next, &item.ids).blank = total + row[0] as f64;
            for (symbol, &p) in row.iter().enumerate().skip(1) {
                let score = p as f64;
                if score < cutoff || score == NEG {
                    continue;
                }
                let before = if item.ids.last() == Some(&symbol) {
                    let same = entry(&mut next, &item.ids);
                    same.phone = add_log(same.phone, item.phone + score);
                    item.blank
                } else {
                    total
                };
                if before != NEG {
                    item.ids.push(symbol);
                    let extended = entry(&mut next, &item.ids);
                    extended.phone = add_log(extended.phone, before + score);
                    item.ids.pop();
                }
            }
        }
        next.sort_by(|a, b| b.score().total_cmp(&a.score()));
        next.truncate(WIDTH);
        std::mem::swap(&mut next, &mut beam);
        next.clear();
    }
    beam.into_iter()
        .filter(|item| !item.ids.is_empty() && item.score().is_finite())
        .map(|item| (item.ids, add_log(item.blank, item.phone)))
        .collect()
}

/// Full CTC likelihood (including alignments pruned out of the search).
/// Even positions are blanks. Adjacent equal phones cannot skip a blank.
fn likelihood(probs: &[f32], ids: &[usize]) -> f64 {
    let mut mass = vec![NEG; 2 * ids.len() + 1];
    mass[0] = 0.;
    for (t, row) in probs.chunks_exact(PHONES.len()).enumerate() {
        let end = (2 * t + 2).min(mass.len() - 1);
        for j in (1..=end).rev() {
            let mut score = add_log(mass[j], mass[j - 1]);
            let symbol = if j % 2 == 1 {
                let i = j / 2;
                if i > 0 && ids[i] != ids[i - 1] {
                    score = add_log(score, mass[j - 2]);
                }
                ids[i]
            } else {
                0
            };
            mass[j] = score + row[symbol] as f64;
        }
        mass[0] += row[0] as f64;
    }
    let end = mass.len() - 1;
    add_log(mass[end], mass[end - 1])
}

// The ranker is shared between readers. Bidirectional letter states form
// 128-wide attention memory. The phone decoder starts at its time average.
const HIDDEN: usize = 128;
const HALF: usize = HIDDEN / 2;
const RANKER: &str = "readers.0.ranker";

struct Lstm<'a> {
    w: &'a Weights,
    input: String,
    input_bias: String,
    recurrent: String,
    recurrent_bias: String,
}

#[derive(Clone)]
struct State {
    h: Vec<f32>,
    c: Vec<f32>,
}

impl State {
    fn zero(n: usize) -> Self {
        Self {
            h: vec![0.; n],
            c: vec![0.; n],
        }
    }
}

impl<'a> Lstm<'a> {
    fn new(w: &'a Weights, module: &str, suffix: &str) -> Self {
        let key = |name| format!("{RANKER}.{module}.{name}_l0{suffix}");
        Self {
            w,
            input: key("weight_ih"),
            input_bias: key("bias_ih"),
            recurrent: key("weight_hh"),
            recurrent_bias: key("bias_hh"),
        }
    }

    fn step(&self, state: &mut State, x: &[f32]) {
        let mut gates = self.w.dense(&self.input, Some(&self.input_bias), x);
        let hidden = self.w.dense(&self.recurrent, Some(&self.recurrent_bias), &state.h);
        for (v, delta) in gates.iter_mut().zip(hidden) {
            *v += delta;
        }
        let n = state.h.len();
        for i in 0..n {
            state.c[i] = sigmoid(gates[n + i]) * state.c[i] + sigmoid(gates[i]) * gates[2 * n + i].tanh();
            state.h[i] = sigmoid(gates[3 * n + i]) * state.c[i].tanh();
        }
    }
}

struct Ranker<'a> {
    decoder: Lstm<'a>,
    memory: Vec<[f32; HIDDEN]>,
}

impl<'a> Ranker<'a> {
    fn new(w: &'a Weights, spelling: &str) -> Self {
        let ids: Vec<_> = spelling.chars().map(encode_char).collect();
        let x = w.embedding("readers.0.ranker.letters", &ids);
        let mut memory = vec![[0.; HIDDEN]; ids.len()];
        for (offset, suffix) in [(0, ""), (HALF, "_reverse")] {
            let cell = Lstm::new(w, "encoder", suffix);
            let mut state = State::zero(HALF);
            for j in 0..ids.len() {
                let i = if offset == 0 { j } else { ids.len() - j - 1 };
                cell.step(&mut state, &x[i * HALF..(i + 1) * HALF]);
                memory[i][offset..offset + HALF].copy_from_slice(&state.h);
            }
        }
        Self {
            decoder: Lstm::new(w, "decoder", ""),
            memory,
        }
    }

    fn score(&self, options: &mut [(Phones, f64)]) {
        let mut init = State::zero(HIDDEN);
        for row in &self.memory {
            for (x, y) in init.h.iter_mut().zip(row) {
                *x += y;
            }
        }
        for x in &mut init.h {
            *x /= self.memory.len() as f32;
        }
        self.descend(init, PHONES.len(), 0, 0., options);
    }

    fn output(&self, h: &[f32], depth: usize) -> Vec<f32> {
        let w = self.decoder.w;
        let query = w.linear("readers.0.ranker.query", h);
        let mut attention: Vec<_> = self
            .memory
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let dot = query.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
                let delta = 1.15 * depth as f32 - i as f32;
                dot / (HIDDEN as f32).sqrt() - 0.25 * delta * delta
            })
            .collect();
        softmax(&mut attention);
        let mut joined = [0.; 2 * HIDDEN];
        joined[..HIDDEN].copy_from_slice(h);
        for (row, p) in self.memory.iter().zip(attention) {
            for (x, value) in joined[HIDDEN..].iter_mut().zip(row) {
                *x += p * value;
            }
        }
        let mut y = w.linear("readers.0.ranker.output.0", &joined);
        y.iter_mut().for_each(|v| *v = v.tanh());
        let mut logits = w.linear("readers.0.ranker.output.3", &y);
        log_softmax(&mut logits);
        logits
    }

    /// Sorted alternatives share one decoder step per distinct prefix. Only
    /// 6–22 letter spellings enter the ranker, so depth is bounded at 48.
    fn descend(&self, mut state: State, prev: usize, depth: usize, score: f32, mut options: &mut [(Phones, f64)]) {
        let x = self.decoder.w.embedding("readers.0.ranker.phones", &[prev]);
        self.decoder.step(&mut state, &x);
        let logits = self.output(&state.h, depth);
        if options[0].0.len() == depth {
            // Blank (id zero) terminates the sequence and participates in the mean.
            options[0].1 = (8. * (score + logits[0]) / (depth + 1) as f32) as f64;
            options = &mut options[1..];
        }
        while !options.is_empty() {
            let id = options[0].0[depth];
            let n = options.iter().take_while(|item| item.0[depth] == id).count();
            let (group, rest) = options.split_at_mut(n);
            self.descend(state.clone(), id, depth + 1, score + logits[id], group);
            options = rest;
        }
    }
}

fn both_gates(w: &Weights, readers: &[Vec<Word>; 2], i: usize) -> bool {
    readers.iter().enumerate().all(|(r, words)| {
        let mut hidden = w.linear(&format!("gates.{r}.0"), &words[i].spelling);
        hidden.iter_mut().for_each(|v| *v = gelu(*v));
        w.linear(&format!("gates.{r}.2"), &hidden)[0] >= 0.
    })
}

fn context_vote(w: &Weights, readers: &[Vec<Word>; 2], i: usize, first: &[usize], second: &[usize], gap: f64) -> f64 {
    let width = readers[0][i].spelling.len();
    let mut input = Vec::with_capacity(8 * width);
    for words in readers {
        for offset in [-2, -1, 1, 2] {
            if let Some(word) = words.get(i.wrapping_add_signed(offset)) {
                input.extend_from_slice(&word.spelling);
            } else {
                input.resize(input.len() + width, 0.);
            }
        }
    }
    layer_norm(&mut input, 8 * width);
    let mut hidden = w.linear("chooser.1", &input);
    hidden.iter_mut().for_each(|v| *v = gelu(*v));
    let y = w.linear("chooser.4", &hidden);
    // Dot product with the normalized difference of two position-wise
    // one-hot vectors. Missing positions use the blank id.
    let mut diff = 0.;
    let mut norm2: f32 = 0.;
    for j in 0..first.len().max(second.len()) {
        let a = first.get(j).copied().unwrap_or(0);
        let b = second.get(j).copied().unwrap_or(0);
        if a != b {
            diff += y[j * PHONES.len() + a] - y[j * PHONES.len() + b];
            norm2 += 2.;
        }
    }
    let preference = diff / norm2.sqrt();
    2. * (gap / 2.).tanh() + (preference as f64 / 2.).tanh()
}

fn best(options: &[(Phones, f64)], prior: &[(Phones, f64)]) -> usize {
    let mut index = 0;
    let mut score = NEG;
    for (ids, mass) in options {
        if !ids.is_empty() {
            let i = prior.binary_search_by(|item| item.0.cmp(ids)).unwrap();
            let value = mass + 0.5 * prior[i].1;
            if value > score {
                score = value;
                index = i;
            }
        }
    }
    index
}

fn choose(w: &Weights, readers: &[Vec<Word>; 2], i: usize, word: &str) -> Result<Phones, String> {
    let ranked = (6..=22).contains(&word.len()) && word.bytes().all(|c| c.is_ascii_alphabetic());
    let mut probs = [&readers[0][i], &readers[1][i]].map(|x| x.logits.clone());
    let beams = probs.each_mut().map(|raw| {
        let single = if ranked { None } else { Some(greedy(raw)) };
        for row in raw.chunks_exact_mut(PHONES.len()) {
            log_softmax(row);
        }
        if let Some(ids) = single {
            vec![(ids, 0.)]
        } else {
            prefixes(raw)
        }
    });
    let mut pool: Beam = beams
        .iter()
        .flatten()
        .filter(|item| !item.0.is_empty())
        .map(|item| (item.0.clone(), 0.))
        .collect();
    pool.sort_by(|a, b| a.0.cmp(&b.0));
    pool.dedup_by(|a, b| a.0 == b.0);
    if pool.is_empty() || beams.iter().any(Vec::is_empty) {
        return Err(format!("No nonempty pronunciation for {word:?}"));
    }
    if pool.len() == 1 {
        return Ok(pool.pop().unwrap().0);
    }
    if ranked {
        Ranker::new(w, word).score(&mut pool);
    }
    let [a, b] = beams.each_ref().map(|beam| best(beam, &pool));
    let mut winner = 0;
    for j in 0..pool.len() {
        let (ids, score) = &mut pool[j];
        *score = 0.5 * (likelihood(&probs[0], ids) + likelihood(&probs[1], ids) + *score);
        if pool[j].1 > pool[winner].1 {
            winner = j;
        }
    }
    if readers[0].len() > 1
        && a != b
        && (winner == a || winner == b)
        && pool[a].0.len().max(pool[b].0.len()) <= 24
        && both_gates(w, readers, i)
    {
        let vote = context_vote(w, readers, i, &pool[a].0, &pool[b].0, pool[a].1 - pool[b].1);
        if vote != 0. {
            winner = if vote > 0. { a } else { b };
        }
    }
    Ok(pool.swap_remove(winner).0)
}

/// Whether the second reading of a word such as "tears" fits its sentence better.
pub(crate) fn second_form(w: &Weights, text: &str, spans: &[(usize, usize)], i: usize) -> bool {
    let readers = [0, 1].map(|index| forward(w, index, text, spans));
    let width = readers[0][i].context.len();
    let mut input = readers
        .iter()
        .flat_map(|r| r[i].context.iter().copied())
        .collect::<Vec<_>>();
    for words in &readers {
        for offset in [-2, -1, 1, 2] {
            match words.get(i.wrapping_add_signed(offset)) {
                Some(word) => input.extend_from_slice(&word.spelling),
                None => input.resize(input.len() + width, 0.),
            }
        }
    }
    let size = input.len();
    layer_norm(&mut input, size);
    let score = |n: usize| {
        let mut hidden = w.linear(&format!("forms.{n}.2"), &input);
        hidden.iter_mut().for_each(|v| *v = gelu(*v));
        w.linear(&format!("forms.{n}.5"), &hidden)[0]
    };
    (0..3).map(score).sum::<f32>() > 0.
}

pub(crate) fn predict(w: &Weights, text: &str, spans: &[(usize, usize)]) -> Result<(Vec<Phones>, Vec<f32>), String> {
    let chars: Vec<_> = text.chars().collect();
    let readers = [0, 1].map(|index| forward(w, index, text, spans));
    let mut ids = Vec::with_capacity(spans.len());
    let mut contexts = Vec::new();
    for (i, &(start, len)) in spans.iter().enumerate() {
        let word: String = chars[start..start + len].iter().collect();
        ids.push(choose(w, &readers, i, &word)?);
        contexts.extend_from_slice(&readers[0][i].context);
    }
    Ok((ids, contexts))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary(rows: &[[f32; 2]]) -> Vec<f32> {
        let mut result = vec![f32::NEG_INFINITY; PHONES.len() * rows.len()];
        for (row, probs) in result.chunks_exact_mut(PHONES.len()).zip(rows) {
            row[0] = probs[0].ln();
            row[1] = probs[1].ln();
        }
        result
    }

    #[test]
    fn ctc_merges_alignments_and_requires_blank_between_repeats() {
        let x = binary(&[[0.5, 0.5]; 3]);
        let beam = prefixes(&x);
        assert_eq!(beam.len(), 2);
        assert_eq!(beam[0].0, [1]);
        assert_eq!(beam[1].0, [1, 1]);
        for ((ids, p), expected) in beam.iter().zip([6. / 8., 1. / 8.]) {
            assert!((p.exp() - expected).abs() < 1e-6);
            assert!((likelihood(&x, ids) - p).abs() < 1e-6);
        }
        let repeats = binary(&[[0., 1.], [0., 1.], [1., 0.], [0., 1.]]);
        assert_eq!(greedy(&repeats), [1, 1]);
        assert_eq!(likelihood(&repeats, &[1, 1]), 0.);
        assert_eq!(likelihood(&repeats, &[1]), NEG);
    }
}
