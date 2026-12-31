//! These need the model. Run with cargo test --release -- --ignored
use minivoice::{Voice, SAMPLE_RATE};
use std::{fs, path::PathBuf, process::Command};

fn model() -> PathBuf {
    PathBuf::from(env!("MINIVOICE_MODEL"))
}

fn sounds(voice: &Voice, text: &str, word: &str) -> String {
    let words = voice.readings(text).unwrap();
    words.into_iter().find(|(w, _)| w == word).unwrap().1
}

#[test]
#[ignore = "requires the model"]
fn learned_words_and_context_are_inside_the_model() {
    let voice = Voice::load(model()).unwrap();
    assert_eq!(sounds(&voice, "The office opens in July.", "July"), "JH UW0 L AY1");
    assert_eq!(
        sounds(&voice, "He said they couldn't come.", "couldn't"),
        "K UH1 D AH0 N T"
    );
    assert_eq!(
        sounds(&voice, "She wiped the tears from her cheeks.", "tears"),
        "T IY1 R Z"
    );
    assert_eq!(sounds(&voice, "Strong winds blew all night.", "winds"), "W IH1 N D Z");
}

#[test]
#[ignore = "requires the model"]
fn everyday_text_is_written_out() {
    let voice = Voice::load(model()).unwrap();
    let words: Vec<_> = voice
        .readings("Dr. Lee paid $20 on 3/14.")
        .unwrap()
        .into_iter()
        .map(|w| w.0)
        .collect();
    assert_eq!(words.join(" "), "Doctor Lee paid twenty dollars on March fourteenth");
}

#[test]
#[ignore = "requires the model"]
fn a_voice_repeats_exactly_and_can_be_stopped() {
    let voice = Voice::load(model()).unwrap();
    let input = "The train arrives at noon.";
    let pcm = voice.synthesize(input).unwrap();
    let mut calls = 0;
    let stopped = voice.stream(&format!("{input} Another sentence."), |block| {
        calls += 1;
        assert_eq!(block.pcm, pcm);
        assert_eq!(block.pause_samples, SAMPLE_RATE * 180 / 1000);
        Err("stop".to_owned())
    });
    assert_eq!((calls, stopped.unwrap_err().as_str()), (1, "stop"));
    assert_eq!(voice.synthesize(input).unwrap(), pcm);
}

#[test]
#[ignore = "requires the model"]
fn command_line_keeps_existing_files_and_removes_incomplete_ones() {
    let dir = std::env::temp_dir().join(format!("mini-voice-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let wav = dir.join("voice.wav");
    let run = |text: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mini-voice-cli"));
        command
            .arg("--model")
            .arg(model())
            .arg("--output")
            .arg(&wav)
            .arg("--text")
            .arg(text);
        command.output().unwrap().status.success()
    };
    assert!(!run("???"));
    assert!(!wav.exists());
    assert!(run("A test."));
    let saved = fs::read(&wav).unwrap();
    assert!(!run("Another test."));
    assert_eq!(fs::read(&wav).unwrap(), saved);
    fs::remove_dir_all(dir).unwrap();
}
