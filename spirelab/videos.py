"""Serve finalized game recordings, never arbitrary files from a run."""
import json
import os
from pathlib import Path
import re

ROUTE = re.compile(r"/media/([0-9a-f]{32})/(game\.mp4|cover\.jpg)")


def media_path(root, session, name):
    if name not in ("game.mp4", "cover.jpg", "record.json") or not re.fullmatch("[a-f0-9]{32}", session):
        raise FileNotFoundError
    base = root/"recordings"
    path = base/session/name
    if (path.resolve() != root.resolve()/"recordings"/session/name or not path.is_file()
            or path.is_symlink() or (base/session).is_symlink()):
        raise FileNotFoundError
    return path


def library(root):
    items = []
    base = root/"recordings"
    if not base.is_dir() or base.resolve() != root.resolve()/"recordings":
        return items
    for folder in base.iterdir():
        try:
            meta = json.loads(media_path(root, folder.name, "record.json").read_text(encoding="utf8"))
            size = media_path(root, folder.name, "game.mp4").stat().st_size
            if not isinstance(meta, dict) or not size or size != meta.get("size"):
                continue
            if not isinstance(meta.get("chapters"), list) or not isinstance(meta.get("started"), (int, float)):
                continue
            items.append(dict(meta, id=folder.name))
        except (OSError, ValueError, RuntimeError):
            continue
    return sorted(items, key=lambda x: x["started"], reverse=True)


def byte_range(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip(), flags=re.ASCII)
    if not match or size <= 0:
        raise ValueError
    lo, hi = match.groups()
    if not lo:
        start, end = max(0, size - int(hi)), size - 1
    else:
        start, end = int(lo), min(int(hi), size-1) if hi else size-1
    if start > end:
        raise ValueError
    return start, end


def stream(handler, root, match):
    session, name = match.groups()
    try:
        media_path(root, session, "record.json")
        file = media_path(root, session, name).open("rb")
    except (OSError, RuntimeError):
        return handler.send_error(404)
    with file:
        size = os.fstat(file.fileno()).st_size
        header = handler.headers.get("Range")
        try:
            start, end = byte_range(header, size)
        except ValueError:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        handler.send_response(206 if header else 200)
        if header:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        handler.send_header("Content-Type", "video/mp4" if name.endswith("mp4") else "image/jpeg")
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
        handler.send_header("Cache-Control", "private, max-age=3600")
        left = end-start+1
        handler.send_header("Content-Length", str(left))
        handler.end_headers()
        if handler.command == "HEAD":
            return
        file.seek(start)
        while left > 0:
            chunk = file.read(min(left, 256*1024))
            if not chunk:
                break
            handler.wfile.write(chunk)
            left -= len(chunk)
