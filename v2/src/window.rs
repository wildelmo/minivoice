//! The window program is for Windows. Use mini-voice-cli or the library elsewhere.
#![cfg_attr(windows, windows_subsystem = "windows")]
#[cfg(windows)]
mod app;

#[cfg(windows)]
fn main() {
    app::main();
}

#[cfg(not(windows))]
fn main() {
    eprintln!("This program needs Windows. Use mini-voice-cli instead.");
}
