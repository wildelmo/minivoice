"""Read text into a WAV file, or open the studio page."""

import argparse
import os
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(prog="minivoice2", description=__doc__)
    parser.add_argument("text", nargs="?")
    parser.add_argument("--file", type=Path, help="read a UTF-8 text file")
    parser.add_argument("--output", type=Path, help="a new WAV file")
    parser.add_argument("--studio", action="store_true", help="open the local page")
    parser.add_argument("--port", type=int, help="use another port for the page")
    parser.add_argument("--quiet", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.studio:
        from . import studio

        return studio.main(args.port or studio.PORT, not args.quiet)
    if (args.text is None) == (args.file is None) or args.output is None:
        parser.error("give a text or --file, and --output. Or use --studio.")
    from .voice import Speaker

    try:
        text = args.text if args.file is None else args.file.read_text("utf-8-sig")
        if args.output.exists():
            raise ValueError(f"{args.output} already exists")
        audio = Speaker().wav(text)
        with args.output.open("xb") as stream:
            stream.write(audio)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if sys.stderr is not None or os.name != "nt":
            raise
        import ctypes  # The studio starts without a console, so show the reason in a box.

        ctypes.windll.user32.MessageBoxW(0, str(error), "Mini Voice 2.0 RC2", 16)
