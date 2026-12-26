"""Run a local script reader or render a single WAV from English text."""
import argparse
from pathlib import Path
import torch

from .reader import PORT, Voices, render, serve


def main():
    parser = argparse.ArgumentParser(prog="python -m minivoice", description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--text", help="English text to speak")
    actions.add_argument("--file", type=Path, help="UTF-8 script")
    actions.add_argument("--list", action="store_true", help="Show installed voices and exit")
    parser.add_argument("--voice", help="Voice ID, defaults to trial3 if installed")
    parser.add_argument("--output", type=Path, help="New WAV file for --text or --file")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="Open the reader in your browser")
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        voices = Voices()
        if args.list:
            for key, info in voices.catalog.items():
                print(f"{key:<12} {info['title']:<20} {info['bytes']/1e6:.2f} MB")
            return
        if args.file is None and args.text is None:
            if args.output or args.voice:
                parser.error("Use --file or --text with --voice or --output.")
            return serve(voices, args.port, args.open)
        if not args.output or args.output.suffix.lower() != ".wav":
            parser.error("Choose a new WAV path with --output.")
        if args.output.exists():
            parser.error("Output already exists. Choose a new WAV name.")
        text = args.file.read_text(encoding="utf-8-sig") if args.file else args.text
        voice = args.voice or next(iter(voices.catalog))
        audio = render(voices, voice, text)
        with args.output.open("xb") as out:
            out.write(audio)
        print(args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
