//! Mini Voice for Windows: paste text, hear it, save it. The voice is inside this program.
use minivoice::{wav_header, Voice, SAMPLE_RATE};
use std::{
    fs::File,
    io::{BufWriter, Write},
    mem::{size_of, zeroed},
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{
        atomic::{AtomicBool, AtomicIsize, Ordering::SeqCst},
        mpsc::{channel, Receiver, TryRecvError},
        Arc, Mutex, OnceLock,
    },
    thread,
    time::Duration,
};
use windows_sys::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
    Graphics::Gdi::{CreateFontW, DeleteObject, GetSysColorBrush, UpdateWindow, COLOR_BTNFACE},
    Media::Audio::{
        waveOutClose, waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader, waveOutWrite,
        CALLBACK_NULL, HWAVEOUT, WAVEFORMATEX, WAVEHDR, WAVE_FORMAT_PCM, WAVE_MAPPER, WHDR_DONE,
    },
    System::LibraryLoader::GetModuleHandleW,
    UI::{
        Controls::Dialogs::{GetSaveFileNameW, OFN_NOCHANGEDIR, OFN_OVERWRITEPROMPT, OFN_PATHMUSTEXIST, OPENFILENAMEW},
        HiDpi::GetDpiForWindow,
        Input::KeyboardAndMouse::{
            EnableWindow, GetKeyState, IsWindowEnabled, SetFocus, VK_CONTROL, VK_ESCAPE, VK_RETURN,
        },
        WindowsAndMessaging::*,
    },
};

static MODEL: &[u8] = include_bytes!(env!("MINIVOICE_MODEL", "put minivoice.bin beside Cargo.toml"));
/// About an hour of speech.
const LIMIT: usize = 50_000;
const EDIT: usize = 1;
const READ: usize = 2;
const STOP: usize = 3;
const SAVE: usize = 4;
const STATUS: usize = 5;
const NOTE: u32 = WM_APP; // lparam holds a boxed status line, wparam is 1 when the job has ended.
const EM_SETSEL: u32 = 0xb1;
const EM_SETLIMITTEXT: u32 = 0xc5;
const EM_SETMARGINS: u32 = 0xd3;
const HELLO: &str = "Hello! I'm Mini Voice. Paste any text here, then press Read aloud.";

static WINDOW: AtomicIsize = AtomicIsize::new(0);
static JOB: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);
/// The last text spoken to its end, so that saving it does not repeat the work.
static LAST: Mutex<Option<(String, Vec<i16>)>> = Mutex::new(None);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn voice() -> Result<&'static Voice, String> {
    static VOICE: OnceLock<Result<Voice, String>> = OnceLock::new();
    VOICE
        .get_or_init(|| Voice::from_bytes(MODEL))
        .as_ref()
        .map_err(String::clone)
}

fn item(id: usize) -> HWND {
    unsafe { GetDlgItem(WINDOW.load(SeqCst) as HWND, id as i32) }
}

/// Show a line of status from any thread.
fn note(job: &Arc<AtomicBool>, text: String, ended: bool) {
    let current = JOB.lock().unwrap().as_ref().is_some_and(|j| Arc::ptr_eq(j, job));
    if current {
        let line = Box::into_raw(Box::new(text));
        unsafe {
            if PostMessageW(WINDOW.load(SeqCst) as HWND, NOTE, ended as usize, line as isize) == 0 {
                drop(Box::from_raw(line));
            }
        }
    }
}

fn clock(samples: usize) -> String {
    let seconds = ((samples + SAMPLE_RATE / 2) / SAMPLE_RATE).max(1);
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// Play blocks as they arrive. Return early when stopped.
fn play(blocks: Receiver<Vec<i16>>, stop: &AtomicBool) -> Result<(), String> {
    let format = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM as u16,
        nChannels: 1,
        nSamplesPerSec: SAMPLE_RATE as u32,
        nAvgBytesPerSec: 2 * SAMPLE_RATE as u32,
        nBlockAlign: 2,
        wBitsPerSample: 16,
        cbSize: 0,
    };
    let mut device: HWAVEOUT = null_mut();
    if unsafe { waveOutOpen(&mut device, WAVE_MAPPER, &format, 0, 0, CALLBACK_NULL) } != 0 {
        return Err("No speakers or headphones found. Save WAV still works.".into());
    }
    let size = size_of::<WAVEHDR>() as u32;
    // Windows reads each header and its samples until it marks them as done. Both stay boxed until then.
    let mut queue: Vec<(Box<WAVEHDR>, Vec<i16>)> = Vec::new();
    let (mut open, mut failed) = (true, false);
    while (open || !queue.is_empty()) && !stop.load(SeqCst) && !failed {
        match blocks.try_recv() {
            Ok(mut samples) => unsafe {
                let mut header: Box<WAVEHDR> = Box::new(zeroed());
                header.lpData = samples.as_mut_ptr().cast();
                header.dwBufferLength = 2 * samples.len() as u32;
                failed = waveOutPrepareHeader(device, &mut *header, size) != 0;
                if !failed {
                    failed = waveOutWrite(device, &mut *header, size) != 0;
                    queue.push((header, samples));
                }
                continue;
            },
            Err(TryRecvError::Disconnected) => open = false,
            Err(TryRecvError::Empty) => {}
        }
        queue.retain_mut(|(header, _)| unsafe {
            let done = std::ptr::addr_of!(header.dwFlags).read_unaligned() & WHDR_DONE != 0;
            if done {
                waveOutUnprepareHeader(device, &mut **header, size);
            }
            !done
        });
        thread::sleep(Duration::from_millis(15));
    }
    unsafe {
        waveOutReset(device);
        for (header, _) in &mut queue {
            waveOutUnprepareHeader(device, &mut **header, size);
        }
        waveOutClose(device);
    }
    if failed {
        return Err("The sound device stopped. Save WAV still works.".into());
    }
    Ok(())
}

fn speak(text: String, job: Arc<AtomicBool>) -> Result<String, String> {
    let voice = voice()?;
    let (send, blocks) = channel();
    let stop = job.clone();
    let player = thread::spawn(move || play(blocks, &stop));
    let mut all = Vec::new();
    let mut first = true;
    let spoken = voice.stream(&text, |mut p| {
        p.pcm.resize(p.pcm.len() + p.pause_samples, 0);
        all.extend_from_slice(&p.pcm);
        if job.load(SeqCst) || send.send(p.pcm).is_err() {
            return Err(String::new());
        }
        if std::mem::take(&mut first) {
            note(&job, "Speaking...".into(), false);
        }
        Ok(())
    });
    drop(send);
    let length = clock(all.len());
    if spoken.is_ok() {
        *LAST.lock().unwrap() = Some((text, all));
    }
    let played = player.join().map_err(|_| "Playback failed.")?;
    if job.load(SeqCst) {
        return Ok("Stopped.".into());
    }
    played?;
    spoken?;
    Ok(format!("Done. {length} of speech."))
}

fn save(text: String, path: PathBuf, job: Arc<AtomicBool>) -> Result<String, String> {
    let ready = LAST
        .lock()
        .unwrap()
        .as_ref()
        .filter(|(t, _)| *t == text)
        .map(|(_, a)| a.clone());
    let samples = match ready {
        Some(samples) => samples,
        None => {
            let mut all = Vec::new();
            voice()?.stream(&text, |mut p| {
                all.append(&mut p.pcm);
                all.resize(all.len() + p.pause_samples, 0);
                note(&job, format!("Saving... {}", clock(all.len())), false);
                if job.load(SeqCst) {
                    return Err("Stopped. Nothing was saved.".into());
                }
                Ok(())
            })?;
            *LAST.lock().unwrap() = Some((text, all.clone()));
            all
        }
    };
    // Finish the file under another name first, so that a failure cannot damage one that exists.
    let part = path.with_extension("wav.part");
    let write = || -> std::io::Result<()> {
        let mut out = BufWriter::new(File::create(&part)?);
        wav_header(&mut out, 2 * samples.len() as u32)?;
        for s in &samples {
            out.write_all(&s.to_le_bytes())?;
        }
        out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&part, &path)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&part);
        format!("Could not save the file: {e}")
    })?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    Ok(format!("Saved {name}, {} of speech.", clock(samples.len())))
}

fn status(text: &str) {
    unsafe { SetWindowTextW(item(STATUS), wide(text).as_ptr()) };
}

fn busy(on: bool) {
    unsafe {
        EnableWindow(item(READ), !on as i32);
        EnableWindow(item(SAVE), !on as i32);
        EnableWindow(item(STOP), on as i32);
        SetFocus(item(if on { STOP } else { EDIT }));
    }
}

fn text() -> Option<String> {
    let edit = item(EDIT);
    let mut raw = vec![0u16; unsafe { GetWindowTextLengthW(edit) } as usize + 1];
    let n = unsafe { GetWindowTextW(edit, raw.as_mut_ptr(), raw.len() as i32) } as usize;
    let text = String::from_utf16_lossy(&raw[..n]);
    if text.trim().is_empty() {
        status("Type or paste some text first.");
        return None;
    }
    if text.chars().count() > LIMIT {
        status("That is too long for one go. Use up to 50,000 characters.");
        return None;
    }
    Some(text)
}

fn stop() {
    if let Some(job) = JOB.lock().unwrap().as_ref() {
        job.store(true, SeqCst);
    }
}

fn start(line: &str, work: impl FnOnce(Arc<AtomicBool>) -> Result<String, String> + Send + 'static) {
    stop();
    let job = Arc::new(AtomicBool::new(false));
    *JOB.lock().unwrap() = Some(job.clone());
    busy(true);
    status(line);
    thread::spawn(move || {
        let inner = job.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(inner)));
        let line = result.unwrap_or_else(|_| Err("Something went wrong with this text.".into()));
        note(&job, line.unwrap_or_else(|e| e), true);
    });
}

fn choose_file(window: HWND) -> Option<PathBuf> {
    let mut name = [0u16; 4096];
    let start = wide("speech.wav");
    name[..start.len()].copy_from_slice(&start);
    let kinds: Vec<u16> = "WAV audio\0*.wav\0\0".encode_utf16().collect();
    let ending = wide("wav");
    let mut ask: OPENFILENAMEW = unsafe { zeroed() };
    ask.lStructSize = size_of::<OPENFILENAMEW>() as u32;
    ask.hwndOwner = window;
    ask.lpstrFilter = kinds.as_ptr();
    ask.lpstrFile = name.as_mut_ptr();
    ask.nMaxFile = name.len() as u32;
    ask.lpstrDefExt = ending.as_ptr();
    ask.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if unsafe { GetSaveFileNameW(&mut ask) } == 0 {
        return None;
    }
    let n = name.iter().position(|&c| c == 0)?;
    Some(Path::new(&String::from_utf16(&name[..n]).ok()?).to_owned())
}

fn command(window: HWND, id: usize) {
    match id {
        READ => {
            if let Some(text) = text() {
                start("Preparing...", move |job| speak(text, job));
            }
        }
        STOP => {
            stop();
            status("Stopping...");
        }
        SAVE => {
            if let Some(text) = text() {
                if let Some(path) = choose_file(window) {
                    start("Saving...", move |job| save(text, path, job));
                }
            }
        }
        _ => {}
    }
}

/// Fit the controls to the window at its screen's scale.
fn arrange(window: HWND) {
    static FONT: AtomicIsize = AtomicIsize::new(0);
    static SCALE: AtomicIsize = AtomicIsize::new(0);
    unsafe {
        let dpi = GetDpiForWindow(window).max(96) as i32;
        let px = |v: i32| v * dpi / 96;
        if SCALE.swap(dpi as isize, SeqCst) != dpi as isize {
            let face = wide("Segoe UI");
            let font = CreateFontW(-px(16), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
            for id in EDIT..=STATUS {
                SendMessageW(item(id), WM_SETFONT, font as usize, 1);
            }
            let old = FONT.swap(font as isize, SeqCst);
            if old != 0 {
                DeleteObject(old as _);
            }
            SendMessageW(item(EDIT), EM_SETMARGINS, 3, ((px(10) << 16) | px(10)) as isize);
        }
        let mut r: RECT = zeroed();
        GetClientRect(window, &mut r);
        let (gap, high) = (px(14), px(36));
        let row = r.bottom - gap - high;
        MoveWindow(item(EDIT), gap, gap, r.right - 2 * gap, (row - 2 * gap).max(0), 1);
        let mut x = gap;
        for (id, width) in [(READ, px(120)), (STOP, px(80)), (SAVE, px(120))] {
            MoveWindow(item(id), x, row, width, high, 1);
            x += width + px(8);
        }
        MoveWindow(
            item(STATUS),
            x + px(6),
            row + px(7),
            (r.right - x - gap - px(6)).max(0),
            high - px(7),
            1,
        );
    }
}

unsafe extern "system" fn handle(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match message {
        WM_COMMAND if (w >> 16) as u32 == BN_CLICKED => command(window, w & 0xffff),
        NOTE => {
            let line = unsafe { Box::from_raw(l as *mut String) };
            status(&line);
            if w == 1 {
                busy(false);
            }
        }
        WM_SIZE => arrange(window),
        WM_DPICHANGED => unsafe {
            let r = &*(l as *const RECT);
            let flags = SWP_NOZORDER | SWP_NOACTIVATE;
            SetWindowPos(
                window,
                null_mut(),
                r.left,
                r.top,
                r.right - r.left,
                r.bottom - r.top,
                flags,
            );
        },
        WM_GETMINMAXINFO => unsafe {
            let dpi = GetDpiForWindow(window).max(96) as i32;
            (*(l as *mut MINMAXINFO)).ptMinTrackSize.x = 620 * dpi / 96;
            (*(l as *mut MINMAXINFO)).ptMinTrackSize.y = 300 * dpi / 96;
        },
        WM_DESTROY => {
            stop();
            unsafe { PostQuitMessage(0) };
        }
        _ => return unsafe { DefWindowProcW(window, message, w, l) },
    }
    0
}

pub fn main() {
    unsafe {
        let instance = GetModuleHandleW(null());
        let class = wide("MiniVoiceWindow");
        let title = wide("Mini Voice 2.0");
        let mut kind: WNDCLASSW = zeroed();
        kind.lpfnWndProc = Some(handle);
        kind.hInstance = instance;
        kind.lpszClassName = class.as_ptr();
        kind.hCursor = LoadCursorW(null_mut(), IDC_ARROW);
        kind.hIcon = LoadIconW(null_mut(), IDI_APPLICATION);
        kind.hbrBackground = GetSysColorBrush(COLOR_BTNFACE);
        RegisterClassW(&kind);
        let style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
        let place = (CW_USEDEFAULT, CW_USEDEFAULT);
        let window = CreateWindowExW(
            0,
            class.as_ptr(),
            title.as_ptr(),
            style,
            place.0,
            place.1,
            800,
            560,
            null_mut(),
            null_mut(),
            instance,
            null(),
        );
        if window.is_null() {
            return;
        }
        WINDOW.store(window as isize, SeqCst);
        let child = |name: &str, label: &str, id: usize, style: u32, edge: u32| {
            let (name, label) = (wide(name), wide(label));
            let style = WS_CHILD | WS_VISIBLE | style;
            CreateWindowExW(
                edge,
                name.as_ptr(),
                label.as_ptr(),
                style,
                0,
                0,
                0,
                0,
                window,
                id as _,
                instance,
                null(),
            );
        };
        let lines = (ES_MULTILINE | ES_WANTRETURN | ES_AUTOVSCROLL) as u32;
        child("EDIT", HELLO, EDIT, WS_VSCROLL | WS_TABSTOP | lines, WS_EX_CLIENTEDGE);
        child("BUTTON", "&Read aloud", READ, WS_TABSTOP | BS_PUSHBUTTON as u32, 0);
        child("BUTTON", "S&top", STOP, WS_TABSTOP | BS_PUSHBUTTON as u32, 0);
        child("BUTTON", "&Save WAV...", SAVE, WS_TABSTOP | BS_PUSHBUTTON as u32, 0);
        child(
            "STATIC",
            "An AI voice. Your text stays on this computer.",
            STATUS,
            0x4000,
            0,
        ); // SS_ENDELLIPSIS
        SendMessageW(item(EDIT), EM_SETLIMITTEXT, 2 * LIMIT, 0);
        let dpi = GetDpiForWindow(window).max(96) as i32;
        SetWindowPos(
            window,
            null_mut(),
            0,
            0,
            800 * dpi / 96,
            560 * dpi / 96,
            SWP_NOMOVE | SWP_NOZORDER,
        );
        arrange(window);
        busy(false);
        SendMessageW(item(EDIT), EM_SETSEL, 0, -1);
        ShowWindow(window, SW_SHOWDEFAULT);
        UpdateWindow(window);
        thread::spawn(voice); // Unpack the voice before the first click.
        let mut m: MSG = zeroed();
        while GetMessageW(&mut m, null_mut(), 0, 0) > 0 {
            if m.message == WM_KEYDOWN {
                let control = GetKeyState(VK_CONTROL as i32) < 0;
                let idle = IsWindowEnabled(item(READ)) != 0;
                if control && m.wParam == VK_RETURN as usize {
                    if idle {
                        command(window, READ);
                    }
                    continue;
                }
                if control && m.wParam == b'A' as usize && m.hwnd == item(EDIT) {
                    SendMessageW(item(EDIT), EM_SETSEL, 0, -1);
                    continue;
                }
                if m.wParam == VK_ESCAPE as usize {
                    if !idle {
                        command(window, STOP);
                    }
                    continue;
                }
            }
            if IsDialogMessageW(window, &m) == 0 {
                TranslateMessage(&m);
                DispatchMessageW(&m);
            }
        }
    }
}
