"""Save a single local run with the interactive dashboard for offline viewing."""
import argparse
import base64
import json
from pathlib import Path

from .monitor import WEB, snapshot


def render(run):
    data = snapshot(run)
    if not data["names"]:
        raise ValueError("No training records")
    data["names"] = [data["name"]]
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    def load(name):
        return (WEB / name).read_text(encoding="utf8")
    html = load("index.html")
    mark = base64.b64encode((WEB / "mark.svg").read_bytes()).decode("ascii")
    html = html.replace("mark.svg", "data:image/svg+xml;base64," + mark)
    html = html.replace('<link rel="stylesheet" href="style.css">', "<style>" + load("style.css") + "</style>")
    for name in ["scene.js", "app.js"]:
        html = html.replace(f'<script src="{name}"></script>', "<script>" + load(name) + "</script>")
    return html.replace("</head>", '<script type="application/json" id="offline">' + payload + "</script></head>", 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", default="")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("Select an .html output file")
    page = render(args.run)
    with args.output.open("x", encoding="utf8") as file:
        file.write(page)
