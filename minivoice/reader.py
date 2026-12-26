"""Local Mini Voice listening desk. Read English scripts with the exported CPU voices."""
import io
import json
import os
from pathlib import Path
import re
import select
import subprocess
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from .english5 import phone_ids
from .network import RATE
from .signal import pcm16
from .voice import MODELS, load, speak, verified

HOST = "127.0.0.1"
PORT = 8766
LIMIT = 12000


def phrases(text):
    """Prefer clause boundaries. Keep the input comfortably inside both readers' limits."""
    if len(text) <= 320 and len(phone_ids(text)) <= 240:
        yield text
        return
    spaces = [m.start() for m in re.finditer(r"\s+", text)]
    if not spaces:
        raise ValueError("Split the unusually long word or number.")
    center = len(text) / 2
    split = min(spaces, key=lambda i: abs(i - center) - (center / 3 if text[i-1] in ",;:" else 0))
    yield from phrases(text[:split].rstrip())
    yield from phrases(text[split:].lstrip())


def plan(text):
    if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
        raise ValueError("Enter between 1 and 12,000 characters of English text.")
    parts = []
    for line in text.splitlines():
        line = " ".join(line.split()).replace("…", ".")
        if not line:
            continue
        for sentence in re.split(r'(?<=[.!?])\s+(?![a-z])', line):
            for phrase in phrases(sentence):
                parts.append((phrase, 65))
            parts[-1] = (parts[-1][0], 160)
        parts[-1] = (parts[-1][0], 440)
    if not parts or len(parts) > 500:
        raise ValueError("Use up to 500 short passages per reading.")
    parts[-1] = (parts[-1][0], 0)
    return parts


def native(exe, text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "speech.wav"
        result = subprocess.run([str(exe), text, str(path)], cwd=exe.parent, timeout=60,
                                capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise ValueError("This older voice could not read a phrase. Simplify punctuation or try Trial 3.")
        with wave.open(str(path)) as source:
            if source.getparams()[:3] != (1, 2, RATE):
                raise ValueError("Unexpected native audio format.")
            return source.readframes(source.getnframes())


class Voices:
    """Discover the installed variants and load neural weights on first use."""

    def __init__(self):
        self.catalog = {}
        self.neural = {}
        self.loaded = {}
        self.executables = {}
        for folder, key, detail_key, suffix in [
            ("trial3", "trial3", "pattern", ""),
            ("trial3-int8", "trial3_8", "pattern_8", " · INT8"),
        ]:
            path = MODELS / folder
            if not (path / "weights.pt").is_file():
                continue
            size = (path / "weights.pt").stat().st_size
            self.catalog[key] = dict(title="Trial 3" + suffix, bytes=size)
            self.neural[key] = (path, bool(suffix), False)
            if (path / "detail.pt").is_file():
                total = size + (path / "detail.pt").stat().st_size
                title = "Detail · INT8" if suffix else "Trial 3 · Detail"
                self.catalog[detail_key] = dict(title=title, bytes=total)
                self.neural[detail_key] = (path, bool(suffix), True)
        for key, name, title in [("harmonic", "harmonic09", "Harmonic 09"), ("mixed", "mixed02", "Mixed 02")]:
            exe = MODELS / name / "minivoice.exe"
            if os.name == "nt" and exe.exists():
                verified(exe)
                size = verified(exe.with_name("minivoice.bin"))
                self.executables[key] = exe
                self.catalog[key] = dict(title=title, bytes=size)
        if not self.catalog:
            raise ValueError("No supported models found. Restore the models directory.")

    @torch.inference_mode()
    def read(self, voice, text):
        if voice in self.executables:
            return native(self.executables[voice], text)
        folder, quantized, detail = self.neural[voice]
        if folder not in self.loaded:
            self.loaded[folder] = load(folder, quantized, (folder / "detail.pt").is_file())
        base, decoder, branch = self.loaded[folder]
        return pcm16(speak(base, decoder, branch if detail else None, text))


def render(voices, voice, text, cancelled=lambda: False):
    if not isinstance(voice, str) or voice not in voices.catalog:
        raise ValueError("Select an available voice.")
    parts = plan(text)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        for index, (phrase, pause) in enumerate(parts, 1):
            if cancelled():
                raise ConnectionAbortedError()
            try:
                samples = np.frombuffer(voices.read(voice, phrase), dtype="<i2").copy()
            except ValueError as exc:
                raise ValueError(f"Passage {index}. {exc}") from exc
            if not len(samples) or not samples.any():
                raise ValueError(f"No speech in passage {index}. Try rewording it.")
            if len(parts) > 1:
                n = min(len(samples)//2, RATE//250)
                ramp = np.linspace(0, 1, n)
                samples[:n] = samples[:n] * ramp
                samples[-n:] = samples[-n:] * ramp[::-1]
            out.writeframesraw(samples.tobytes())
            out.writeframesraw(bytes(2 * (pause * RATE // 1000)))
            if out.getnframes() > 30 * 60 * RATE:
                raise ValueError("Split scripts longer than 30 minutes into separate readings.")
    return buffer.getvalue()


class Reader(BaseHTTPRequestHandler):
    busy = threading.Lock()

    def reply(self, status, content, mime="text/plain; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; media-src blob:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def local(self):
        return self.headers.get("Host") == f"{HOST}:{self.server.server_port}"

    def do_GET(self):
        if not self.local():
            return self.reply(403, b"Local access only")
        if self.path == "/":
            return self.reply(200, Path(__file__).with_name("reader.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/voices":
            return self.reply(200, json.dumps(self.server.voices.catalog).encode(), "application/json")
        self.reply(404, b"Unknown page")

    def do_POST(self):
        if (not self.local() or self.path != "/read" or self.headers.get_content_type() != "application/json"
                or self.headers.get("Origin") != f"http://{self.headers['Host']}"):
            return self.reply(403, b"Use the local Mini Voice reader.")
        if not self.busy.acquire(blocking=False):
            return self.reply(409, b"Another reading is running. Try again shortly.")
        try:
            self.connection.settimeout(15)
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 80000:
                return self.reply(413, b"Check the script length.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a voice and text.")
            def cancelled():
                return bool(select.select([self.connection], [], [], 0)[0])
            wav = render(self.server.voices, body.get("voice"), body.get("text"), cancelled)
            self.reply(200, wav, "audio/wav")
        except (ConnectionError, TimeoutError):
            pass
        except ValueError as error:
            self.reply(400, str(error).encode())
        except Exception:
            self.reply(500, b"Could not render this passage. Try a shorter sentence or a different voice.")
        finally:
            self.busy.release()


def serve(voices, port, open_browser=False):
    with ThreadingHTTPServer((HOST, port), Reader) as server:
        server.voices = voices
        url = f"http://{HOST}:{server.server_port}/"
        print(f"Mini Voice is ready at {url}  Press Ctrl+C to stop.", flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
