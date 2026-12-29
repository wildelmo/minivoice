// Reproduce the seed-17 float32 phase initialization used by our CPU training
// reference. This MT19937 stream is independent of the text network.
pub(crate) fn uniform(count: usize) -> Vec<f32> {
    let mut state = [0u32; 624];
    state[0] = 17;
    for i in 1..624 {
        let x = state[i - 1];
        state[i] = 1812433253u32
            .wrapping_mul(x ^ (x >> 30))
            .wrapping_add(i as u32);
    }
    let mut result = Vec::with_capacity(count);
    for i in 0..count {
        let k = i % 624;
        let y = (state[k] & 0x80000000) | (state[(k + 1) % 624] & 0x7fffffff);
        let mut x = state[(k + 397) % 624] ^ (y >> 1) ^ (if y & 1 != 0 { 0x9908b0df } else { 0 });
        state[k] = x;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^= x >> 18;
        result.push((x & 0xffffff) as f32 / 16777216.);
    }
    result
}

pub(crate) fn angles(count: usize) -> Vec<f32> {
    let mut values = uniform(count);
    for x in &mut values {
        *x *= std::f32::consts::TAU;
    }
    values
}
