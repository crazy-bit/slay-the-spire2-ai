import gzip
from http.client import HTTPConnection as http_client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from spirelab import monitor, publish, shared


class PublishedDashboard(unittest.TestCase):
    def test_export_and_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/"runs"/"sample"
            run.mkdir(parents=True)
            (run/"config.json").write_text("{}")
            (run/"metrics.jsonl").write_text('{"step":1}\n')
            (run/"latest.pt").write_bytes(b"LOCAL")
            (run/"local.json").write_text('{"private":1}')
            web = root/"site"
            with patch.object(monitor, "RUNS", root/"runs"):
                self.assertEqual(publish.export(web), {})
            self.assertFalse(list(web.rglob("*.pt")))
            self.assertFalse(list(web.rglob("local.json")))
            with patch.object(monitor, "ROOT", web):
                class Server(shared.Shared):
                    datasets = json.loads((web/"payload/index.json").read_text())
                    default = "sample"
                    hosts = ("127.0.0.1",)
                with monitor.ThreadingHTTPServer(("127.0.0.1", 0), Server) as http:
                    threading.Thread(target=http.serve_forever, kwargs={"poll_interval":.02}, daemon=True).start()

                    def request(url, **headers):
                        conn = http_client("127.0.0.1", http.server_port, timeout=3)
                        try:
                            conn.request("GET", url, headers=headers)
                            res = conn.getresponse()
                            body = res.read()
                            if res.getheader("Content-Encoding") == "gzip":
                                body = gzip.decompress(body)
                            return res.status, body
                        finally:
                            conn.close()

                    try:
                        code, body = request("/api/data", **{"Accept-Encoding":"gzip"})
                        self.assertEqual(code, 200)
                        data = json.loads(body)
                        self.assertEqual(data["streams"]["metrics"]["rows"], [{"step":1}])
                        offsets = "&".join(f"{k}={s['next']}" for k,s in data["streams"].items())
                        data = json.loads(request("/api/data?"+offsets)[1])
                        self.assertEqual(data["streams"]["metrics"]["rows"], [])
                        self.assertEqual(request("/api/data?run=../")[0], 400)
                        self.assertEqual(request("/api/data", Host="unknown")[0], 403)
                        self.assertEqual(request("/payload/index.json")[0], 404)
                        self.assertEqual(request("/local.json")[0], 404)
                    finally:
                        http.shutdown()
