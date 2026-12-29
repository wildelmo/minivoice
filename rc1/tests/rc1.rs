//! Run with --release --test rc1 -- --ignored and the verified local export.
use minivoice::{Voice, SAMPLE_RATE};
use std::{fs, path::PathBuf, process::Command};

fn model() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("minivoice.bin")
}

#[test]
#[ignore = "requires the local model"]
fn reuse_voice_and_cancel_after_first_passage() {
    let voice = Voice::load(model()).unwrap();
    let input = "We wrote down the word glassblower.";
    let pcm = voice.synthesize(input).unwrap();
    let mut callbacks = 0;
    let stopped = voice.stream(&format!("{input} Another sentence."), |block| {
        callbacks += 1;
        assert_eq!(block.pcm, pcm);
        assert_eq!(block.pause_samples, SAMPLE_RATE * 180 / 1000);
        assert_eq!(block.words[5].1, "G L AE1 S B L OW2 ER0");
        Err("stop".to_owned())
    });
    assert_eq!(callbacks, 1);
    assert_eq!(stopped.unwrap_err(), "stop");
    assert_eq!(voice.synthesize(input).unwrap(), pcm);
}

#[test]
#[ignore = "requires the local model"]
fn cli_preserves_user_files_and_removes_incomplete_output() {
    let dir = model()
        .parent()
        .unwrap()
        .join(format!("test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let wav = dir.join("voice.wav");
    let trace = dir.join("trace.txt");
    fs::write(&trace, b"keep").unwrap();
    let run = |text: &str| {
        Command::new(env!("CARGO_BIN_EXE_minivoice"))
            .arg("--model")
            .arg(model())
            .arg("--output")
            .arg(&wav)
            .arg("--trace")
            .arg(&trace)
            .arg("--text")
            .arg(text)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(!run("A test."));
    assert_eq!(fs::read(&trace).unwrap(), b"keep");
    assert!(!wav.exists());
    fs::remove_file(&trace).unwrap();
    assert!(!run("???"));
    assert!(!wav.exists() && !trace.exists());
    assert!(run("A test."));
    let original = fs::read(&wav).unwrap();
    assert_eq!(&original[..4], b"RIFF");
    assert!(!run("Different words."));
    assert_eq!(fs::read(&wav).unwrap(), original);
    fs::remove_file(trace).unwrap();
    fs::remove_file(wav).unwrap();
    fs::remove_dir(dir).unwrap();
}
