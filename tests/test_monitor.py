import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spirelab import monitor


class MonitorTest(unittest.TestCase):
    def test_incremental_reads_preserve_partial_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.jsonl"
            self.assertEqual(monitor.tail(path, 0)["rows"], [])
            path.write_bytes(b'{"n":1}\n{"n":')
            first = monitor.tail(path, 0)
            self.assertEqual(first["rows"], [{"n": 1}])
            with path.open("ab") as f:
                f.write(b'2}\n')
            second = monitor.tail(path, first["next"])
            self.assertEqual(second["rows"], [{"n": 2}])
            self.assertEqual(monitor.tail(path, second["next"])["rows"], [])
            self.assertEqual(monitor.tail(path, 2)["from"], 0)
            path.write_bytes(b'{"n":3}\n')
            self.assertEqual(monitor.tail(path, second["next"])["rows"], [{"n": 3}])

    def test_snapshot_isolates_runs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(monitor, "RUNS", Path(tmp)):
            self.assertEqual(monitor.snapshot()["names"], [])
            for name in ["other", "iron-a0-1m"]:
                run = Path(tmp) / name
                run.mkdir()
                (run / "config.json").write_text("{}", encoding="utf8")
                (run / "metrics.jsonl").write_text('{"run":"' + name + '"}\n', encoding="utf8")
            self.assertEqual(monitor.snapshot()["name"], "iron-a0-1m")
            self.assertEqual(monitor.snapshot("other")["streams"]["metrics"]["rows"], [{"run":"other"}])
            with self.assertRaises(ValueError):
                monitor.snapshot("../other")

    def test_offline_export_is_self_contained(self):
        from spirelab import export_dashboard
        content = {"names":["chosen", "other"], "name":"chosen", "message":"</script>测试"}
        with patch.object(export_dashboard, "snapshot", return_value=content):
            html = export_dashboard.render("chosen")
        self.assertNotIn('<script src=', html)
        self.assertNotIn('href="style.css"', html)
        self.assertNotIn('src="mark.svg"', html)
        data = json.loads(html.split('id="offline">')[1].split("</script>")[0])
        self.assertEqual(data["message"], "</script>测试")
        self.assertEqual(data["names"], ["chosen"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires V3")
    def test_health_loss_across_prompts(self):
        from spirelab.rl.rollout import Collector
        sample = Collector.__new__(Collector)
        sample.fight, sample.battles = [None], [[]]
        def state(d, hp, n):
            return dict(decision=d, player=dict(hp=hp), round=n,
                        context=dict(act=2, floor=1, room_type="monster"), enemies=[dict(name="A")])
        frames = [state("combat_play", 15, 1), state("select_cards", 12, 1),
                  state("combat_play", 14, 2), state("card_reward", 10, 2)]
        for old, new in zip(frames, frames[1:]):
            sample.track(0, old, new, False)
        self.assertIsNone(sample.fight[0])
        self.assertEqual(sample.battles[0], [dict(act=2, floor=1, room="monster",
                                                  enemy="A", loss=7, rounds=2)])
