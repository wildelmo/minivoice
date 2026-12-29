"""Package the verified Windows RC1 binary, its companion model and documentation."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "mini-voice-2.0-rc1-windows-x64.zip"
EXPECTED = {
    "minivoice.exe": "03a80f15657b32b39ad7fe8ad55989b1dcab0aaecc97be007192794f98ab4439",
    "minivoice.bin": "bac3fbfc81ef48614aeb53bc604f92d806177befdf80024194f4b29d16e1b43f",
}


def main():
    files = [HERE / name for name in (*EXPECTED, "MODEL_CARD.md", "README.md", "THIRD-PARTY.txt")]
    files.extend([HERE.parent / "LICENSE", HERE.parent / "NOTICE"])
    contents = {path.name: path.read_bytes() for path in files}
    for name, checksum in EXPECTED.items():
        if sha256(contents[name]).hexdigest() != checksum:
            raise ValueError(f"Unexpected RC1 file {name}")
    with ZipFile(OUTPUT, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with ZipFile(OUTPUT) as archive:
        if any(archive.read(name) != data for name, data in contents.items()):
            raise ValueError("ZIP verification failed")
    print(OUTPUT, OUTPUT.stat().st_size, sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
