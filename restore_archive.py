"""Verify and extract a SpirePilotLab data snapshot without overwriting local work."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ARCHIVE = Path(__file__).resolve().parent/"archive"


def restore(dest, verify=False):
    entries = json.loads((ARCHIVE/"manifest.json").read_text(encoding="utf8"))
    groups = defaultdict(list)
    dest = dest.resolve()
    for bundle, name, length, digest in entries:
        key = PurePosixPath(name)
        if (Path(bundle).name != bundle or any(s in name+bundle for s in ("\\", ":", ".."))
                or key.is_absolute() or key.parts[0] not in ("runs", "reports")):
            raise ValueError("Unexpected path in manifest")
        groups[bundle].append((name, length, digest))
    written = checked = 0
    for bundle, members in groups.items():
        path = ARCHIVE/bundle
        if not path.is_file() or path.stat().st_size < 256 and path.read_bytes().startswith(b"version https://git-lfs"):
            raise RuntimeError(f"Missing LFS object {bundle}. Run git lfs pull first.")
        z = ZipFile(path) if path.suffix == ".zip" else None
        try:
            for name, length, digest in members:
                data = z.read(name) if z else path.read_bytes()
                if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch: {name}")
                checked += 1
                if verify:
                    continue
                target = dest/name
                if not target.resolve().is_relative_to(dest):
                    raise ValueError("Path leaves the destination")
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                        raise FileExistsError(f"{target} differs. Use --dest with a fresh directory.")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(data)
                written += 1
        finally:
            if z:
                z.close()
    print(f"Verified {checked} files, restored {written}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=ARCHIVE.parent)
    p.add_argument("--verify", action="store_true")
    options = p.parse_args()
    restore(options.dest, options.verify)
