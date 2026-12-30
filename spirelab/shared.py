"""Read-only dashboard for precomputed reports. No trainer or SSH configuration."""
import argparse
import gzip
import ipaddress
import json
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from . import monitor, videos

REPORTS = {"v8", "v9", "v10", "v13", "v14"}


class Shared(monitor.Handler):
    timeout = 30

    def do_GET(self):
        if self.headers.get("Host", "").split(":")[0] not in self.hosts:
            return self.send_error(403)
        route = urlsplit(self.path)
        if route.path in monitor.STATIC or videos.ROUTE.fullmatch(route.path) or route.path == "/api/videos":
            return super().do_GET()
        try:
            if route.path == "/api/data":
                args = parse_qs(route.query, max_num_fields=12)
                run = args.get("run", [self.default])[0]
                if run not in self.datasets:
                    return self.send_error(400)
                key, offsets = self.datasets[run]
                if all(args.get(field) == [str(offset)] for field, offset in offsets.items()):
                    key += "-idle"
            elif route.path.startswith("/api/") and route.path[5:] in REPORTS:
                key = route.path[5:]
            else:
                return self.send_error(404)
            data = (monitor.ROOT/"payload"/(key+".json.gz")).read_bytes()
            if "gzip" not in self.headers.get("Accept-Encoding", ""):
                return self.send_data(gzip.decompress(data), "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, OverflowError):
            self.send_error(400)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=ipaddress.IPv4Address, required=True)
    parser.add_argument("--port", type=int, default=8796)
    options = parser.parse_args()
    Shared.hosts = (str(options.host),)
    Shared.datasets = json.loads((monitor.ROOT/"payload/index.json").read_text(encoding="utf8"))
    Shared.default = next(iter(Shared.datasets))
    with ThreadingHTTPServer((str(options.host), options.port), Shared) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
