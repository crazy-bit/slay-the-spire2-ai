import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from spirelab import monitor, videos


class VideoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root/"recordings"/("a"*32)
        folder.mkdir(parents=True)
        self.folder = folder
        self.route = "/media/"+folder.name+"/game.mp4"
        (folder/"game.mp4").write_bytes(b"0123456789")
        (folder/"record.json").write_text(json.dumps(dict(size=10, chapters=[], started=5)))
        p = patch.object(monitor, "RUNS", self.root)
        p.start()
        self.addCleanup(p.stop)
        server = monitor.ThreadingHTTPServer(("127.0.0.1", 0), monitor.Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def get(self, path, method="GET", **headers):
        client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            client.request(method, path, headers=headers)
            response = client.getresponse()
            return response.status, response.headers, response.read()
        finally:
            client.close()

    def test_library_only_contains_completed_recordings(self):
        self.assertEqual(json.loads(self.get("/api/videos")[2])[0]["id"], self.folder.name)
        (self.folder/"game.mp4").write_bytes(b"123")
        self.assertEqual(videos.library(self.root), [])
        (self.folder/"record.json").rename(self.folder/"record.tmp")
        self.assertEqual(self.get(self.route)[0], 404)

    def test_playback_and_seek(self):
        code, headers, data = self.get(self.route, "HEAD")
        self.assertEqual((code, headers["Content-Length"], data), (200, "10", b""))
        self.assertEqual(self.get(self.route)[2], b"0123456789")
        for spec, body in (("2-4", b"234"), ("-4", b"6789"), ("7-", b"789"), ("9-13", b"9")):
            code, headers, data = self.get(self.route, Range="bytes="+spec)
            self.assertEqual((code, headers["Content-Type"], data), (206, "video/mp4", body))
            self.assertEqual(int(headers["Content-Length"]), len(body))
        self.assertEqual(headers["Content-Range"], "bytes 9-9/10")

    def test_reject_invalid_ranges_and_private_files(self):
        for spec in ("-0", "10-", "8-3", "1-2,5-6", "-"):
            self.assertEqual(self.get(self.route, Range="bytes="+spec)[0], 416)
        for path in ("../game.mp4", "encoder.log", "record.json", "%2e%2e/game.mp4"):
            self.assertEqual(self.get(self.route.replace("game.mp4", path))[0], 404)
        self.assertEqual(self.get(self.route, Host="elsewhere")[0], 403)
        self.assertEqual(self.get("/videos")[0], 200)
