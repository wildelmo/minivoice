//! Find the model that the window program carries inside it, and give the program its Windows manifest.
use std::{env, path::PathBuf};

fn main() {
    let home = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let places = [
        env::var_os("MINIVOICE_MODEL").map(PathBuf::from),
        Some(home.join("minivoice.bin")),
        Some(home.join("../local-data/exports/aiden/v2-native/minivoice.bin")),
    ];
    println!("cargo:rerun-if-env-changed=MINIVOICE_MODEL");
    println!("cargo:rerun-if-changed=mini-voice.manifest");
    if let Some(model) = places.into_iter().flatten().find(|p| p.is_file()) {
        println!("cargo:rerun-if-changed={}", model.display());
        println!("cargo:rustc-env=MINIVOICE_MODEL={}", model.display());
    }
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        let manifest = home.join("mini-voice.manifest");
        println!("cargo:rustc-link-arg-bin=mini-voice=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bin=mini-voice=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
