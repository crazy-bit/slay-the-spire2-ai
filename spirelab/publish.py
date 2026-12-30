"""Export read-only dashboard payloads locally and publish via the user's SSH profile."""
import argparse
import gzip
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid

from . import monitor, videos, v8_report, v9_report, v10_report, v13_report, v14_report

ROOT = monitor.ROOT
UNIT = "spirepilot-dashboard.service"


def dump(target, doc):
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for directory, label in [(ROOT, "."), (Path.home(), "<home>")]:
        text = text.replace(json.dumps(str(directory))[1:-1], label)
    if re.search(r'(?i)7656119\d{10}|gh[pors]_[\w-]{24,}|github_pat_[\w-]+|BEGIN [A-Z ]*PRIVATE KEY', text):
        raise ValueError(f"Private identifier in {target.name}")
    target.write_bytes(gzip.compress(text.encode(), compresslevel=5, mtime=0))


def export(dest):
    data = dest/"payload"
    data.mkdir(parents=True)
    (dest/"dashboard").mkdir()
    for name in set(monitor.STATIC.values()):
        shutil.copyfile(monitor.WEB/name, dest/"dashboard"/name)
    package = dest/"spirelab"
    package.mkdir()
    (package/"__init__.py").touch()
    for name in ("monitor.py", "shared.py", "videos.py"):
        shutil.copyfile(ROOT/"spirelab"/name, package/name)
    index = {}
    now = int(time.time())
    for i, run in enumerate(monitor.available()):
        doc = monitor.snapshot(run)
        doc.update(published=now)
        key = f"experiment-{i}"
        dump(data/(key+".json.gz"), doc)
        offsets = {k: v["next"] for k, v in doc["streams"].items()}
        index[run] = [key, offsets]
        doc["streams"] = {k: {"from": v, "next": v, "rows": []} for k, v in offsets.items()}
        dump(data/(key+"-idle.json.gz"), doc)
    if not index:
        raise ValueError("No training runs found")
    (data/"index.json").write_text(json.dumps(index), encoding="utf8")
    for v, module in [(8, v8_report), (9, v9_report), (10, v10_report), (13, v13_report), (14, v14_report)]:
        if v < 13:
            report = getattr(module, f"snapshot_v{v}")(monitor.RUNS/f"iron-a0-v{v}")
        else:
            report = module.snapshot(monitor.RUNS)
        dump(data/f"v{v}.json.gz", report)
    movies = {}
    for clip in videos.library(monitor.RUNS):
        sid = clip["id"]
        folder = dest/"runs"/"recordings"/sid
        folder.mkdir(parents=True)
        for name in ("record.json", "cover.jpg"):
            shutil.copyfile(videos.media_path(monitor.RUNS, sid, name), folder/name)
        movies[sid] = videos.media_path(monitor.RUNS, sid, "game.mp4")
    print("Snapshot:", len(index), "experiments, 5 reports,", len(movies), "videos", flush=True)
    return movies


def unit(directory, host, port):
    return f"""[Unit]
Description=SpirePilot read-only dashboard
After=network-online.target
Wants=network-online.target

[Service]
DynamicUser=yes
WorkingDirectory={directory}/current
ExecStart=/usr/bin/python3 -B -m spirelab.shared --host {host} --port {port}
Restart=on-failure
RestartSec=4
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
RestrictAddressFamilies=AF_INET AF_UNIX
CapabilityBoundingSet=
UMask=0077

[Install]
WantedBy=multi-user.target
"""


def publish(config, tmp):
    host = str(ipaddress.IPv4Address(config["host"]))
    port = int(config.get("port", 8796))
    base = config["directory"]
    if not re.fullmatch(r"/(?:[A-Za-z0-9_-]+/)+slay-the-spire2-ai", base) or not 1024 <= port <= 65535:
        raise ValueError("Expected an absolute project directory and nonprivileged port")
    opts = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12"]

    def ssh(command):
        return subprocess.run(["ssh", *opts, host, "set -eu; "+command], check=True,
                              stdout=subprocess.PIPE, text=True).stdout.strip()

    def send(path, name):
        subprocess.run(["scp", *opts, str(path), f"{host}:{base}/{name}"], check=True)

    stage = tmp/"site"
    movies = export(stage)
    (stage/UNIT).write_text(unit(base, host, port), encoding="utf8", newline="\n")
    bundle = tmp/"site.tar.gz"
    with tarfile.open(bundle, "w:gz", compresslevel=2) as tar:
        tar.add(stage, arcname=".")
    tag = time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8]
    rel = "releases/"+tag
    cd = f"cd {base}; "
    service = "/etc/systemd/system/"+UNIT
    ssh(cd+f"test ! -e {service} || grep -Fxq 'WorkingDirectory={base}/current' {service}; "
        f"mkdir -p media releases; mkdir {rel}")
    send(bundle, tag+".tar.gz")
    checksum = hashlib.sha256(bundle.read_bytes()).hexdigest()
    ssh(cd+f"echo '{checksum}  {tag}.tar.gz' | sha256sum -c -; "
        f"tar -xzf {tag}.tar.gz -C {rel} --no-same-owner; chmod -R a+rX {rel}")
    for sid, path in movies.items():
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        media = f"media/{digest}.mp4"
        if ssh(cd+f"if test -f {media}; then sha256sum {media}; fi").split(" ")[0] != digest:
            print("Uploading video", sid, flush=True)
            send(path, tag+".mp4")
            ssh(cd+f"echo '{digest}  {tag}.mp4' | sha256sum -c -; "
                f"chmod 644 {tag}.mp4; mv -T {tag}.mp4 {media}")
        ssh(cd+f"ln {media} {rel}/runs/recordings/{sid}/game.mp4")
    # Check the new package before switching. Retain the previous release for rollback.
    ssh(cd+f"(cd {rel} && python3 -B -c 'from spirelab import shared; import json; "
        'assert json.load(open("payload/index.json"))'+"'); "
        f"ln -s {rel} next-{tag}; mv -Tf next-{tag} current; "
        f"install -m 644 {rel}/{UNIT} {service}; systemctl daemon-reload; "
        f"systemctl enable {UNIT}; systemctl restart {UNIT}")
    ssh(cd+"python3 - <<'PY'\n"
        "import json, time, urllib.request\n"
        f"url = 'http://{host}:{port}'\n"
        "client = urllib.request.build_opener(urllib.request.ProxyHandler({}))\n"
        "for i in range(10):\n"
        "    try:\n"
        "        with client.open(url+'/api/videos',timeout=3) as resp:\n"
        f"            assert len(json.load(resp)) == {len(movies)}\n"
        "        break\n"
        "    except OSError: time.sleep(.4)\n"
        "else: raise RuntimeError('Health check failed')\nPY")
    print(f"Published {tag} at http://{host}:{port}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"publish.local.json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        publish(json.loads(args.config.read_text(encoding="utf-8-sig")), Path(tmp))
