"""A local page for pasting text and listening. It exits when its last tab closes."""

import base64
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen
import webbrowser

from .voice import Speaker, render


PORT, NAME = 8773, "Mini Voice 2.0 RC2 Studio"
POLICY = ("default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; "
          "img-src data:; frame-ancestors 'none'; base-uri 'none'")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, status=200, mime="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for name, value in (("Content-Type", mime), ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store"), ("Content-Security-Policy", POLICY)):
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def host(self):
        return f"127.0.0.1:{self.server.server_address[1]}"

    def do_GET(self):
        if self.headers.get("Host") != self.host():
            return self.reply({}, 403)
        if self.path == "/":
            return self.reply(Path(__file__).with_name("studio.html").read_bytes(), mime="text/html; charset=utf-8")
        if self.path == "/open":
            return self.stay()
        self.reply(NAME if self.path == "/version" else {}, 200 if self.path == "/version" else 404)

    def stay(self):
        """Hold one connection per tab. The browser drops it when the tab closes."""
        server = self.server
        with server.count:
            server.tabs += 1
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                self.wfile.write(b": open\n\n")
                self.wfile.flush()
                time.sleep(1)
        except OSError:
            pass
        finally:
            with server.count:
                server.tabs -= 1
                server.seen = time.monotonic()

    def do_POST(self):
        server = self.server
        if (self.headers.get("Host") != self.host() or self.headers.get("Origin") != "http://" + self.host()
                or self.headers.get("X-Studio") != "1"):
            return self.reply({}, 403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 180000:
                raise ValueError("Paste a shorter script.")
            request = json.loads(self.rfile.read(size))
            key = request["id"]
            if self.path == "/stop":
                if key in server.jobs:
                    server.jobs[key].set()
                self.reply({})
            elif self.path == "/quit":
                self.reply({})
                threading.Thread(target=server.shutdown).start()
            elif self.path == "/read":
                if not server.slot.acquire(blocking=False):
                    return self.reply(dict(error="Another take is rendering. Try again shortly."), 409)
                try:
                    server.jobs[key] = stopped = threading.Event()
                    speaker = server.speaker.result()
                    start = time.perf_counter()
                    audio, parts = render(speaker, request["text"], stopped)
                    result = dict(parts=parts, audio=base64.b64encode(audio).decode(),
                                  elapsed=time.perf_counter() - start)
                finally:
                    server.jobs.pop(key, None)
                    server.slot.release()
                self.reply(result)
            else:
                self.reply({}, 404)
        except (ValueError, TypeError, KeyError, OSError) as error:
            self.reply(dict(error=str(error)[:400]), 400)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    grace, arrival = 5, 60  # Seconds for a refresh, and for the first tab to appear.
    tabs = 0

    def service_actions(self):
        """Runs about twice a second inside serve_forever."""
        wait = self.arrival if self.seen is None else self.grace
        if self.tabs == 0 and time.monotonic() - (self.seen or self.began) > wait and not self.leaving:
            self.leaving = True
            for stopped in list(self.jobs.values()):
                stopped.set()
            threading.Thread(target=self.shutdown).start()

    allow_reuse_address = False  # Windows would otherwise allow two servers on one port.


def serve(port=PORT, load=Speaker):
    server = Server(("127.0.0.1", port), Handler)
    server.slot, server.count, server.jobs = threading.Lock(), threading.Lock(), {}
    server.began, server.seen, server.leaving = time.monotonic(), None, False
    # Open the page at once. The first reading waits for the voice.
    server.speaker = ThreadPoolExecutor(1).submit(load)
    return server


def main(port=PORT, show=True):
    url = f"http://127.0.0.1:{port}"
    try:
        server = serve(port)
    except OSError:
        if json.load(urlopen(url + "/version", timeout=2)) != NAME:
            raise
        server = None
    if show:
        webbrowser.open(url)
    if server:
        with server:
            server.serve_forever()
