//! Print the passages for each \x1e-separated text on stdin. Compared with Python by native_v2_check.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut out = String::new();
    // With a model, print the words and their sounds instead.
    let voice = std::env::args()
        .nth(1)
        .map(|p| minivoice::Voice::load(p).expect("model"));
    for text in input.split('\x1e') {
        if let Some(voice) = &voice {
            for (word, phones) in voice.readings(text).unwrap_or_default() {
                out += &format!("{word}\t{phones}\n");
            }
            out.push('\x1e');
            continue;
        }
        out += &minivoice::prepare(text);
        out.push('\x1d');
        match minivoice::passages(text) {
            Ok(parts) => {
                for (spoken, letters, pause) in parts {
                    out += &format!("{spoken}\x1f{letters:?}\x1f{pause}\n");
                }
            }
            Err(e) => out += &format!("ERROR {e}"),
        }
        out.push('\x1e');
    }
    io::stdout().write_all(out.as_bytes())
}
