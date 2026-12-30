"""Package the Python RC2 voice, its code and its notices into one ZIP."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
NAME = "mini-voice-2.0-rc2-python"


def main():
    models = json.loads((HERE / "models/manifest.json").read_text("utf8"))
    for name, record in models.items():
        if sha256((HERE / "models" / name).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Unexpected RC2 file {name}")
    files = [HERE / n for n in ("README.md", "MODEL_CARD.md", "THIRD-PARTY.txt", "requirements.txt", "rc2-studio.cmd")]
    files += sorted((HERE / "minivoice2").glob("*.py")) + [HERE / "minivoice2/studio.html", HERE / "tests/test_rc2.py"]
    files += [HERE / "models/manifest.json", *(HERE / "models" / name for name in models)]
    contents = {p.relative_to(HERE).as_posix(): p.read_bytes() for p in files}
    contents.update({n: (HERE.parent / n).read_bytes() for n in ("LICENSE", "NOTICE")})
    # Relative links to the RC1 folder only work inside the repository.
    card = contents["MODEL_CARD.md"].decode("utf8")
    contents["MODEL_CARD.md"] = card.replace("](../rc1/", "](https://github.com/wildelmo/minivoice/blob/main/rc1/").encode()
    output = HERE / f"{NAME}.zip"
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, raw in contents.items():
            archive.writestr(f"{NAME}/{name}", raw)
    with ZipFile(output) as archive:
        if any(archive.read(f"{NAME}/{name}") != raw for name, raw in contents.items()):
            raise ValueError("ZIP verification failed")
    print(output, output.stat().st_size, sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
