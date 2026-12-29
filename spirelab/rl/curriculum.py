"""Full-game, outcome-based reward curriculum for V4."""
from collections import deque


class Curriculum:
    # Additional rewards for entering act 2, entering act 3, winning.
    bonuses = {1: (1.2, 1., 2.), 2: (.4, 2., 2.), 3: (.4, .8, 4.)}
    thresholds = {1: 20, 2: 5}
    window = 100

    def __init__(self, state=None):
        state = state or {}
        self.stage = state.get("stage", 1)
        self.history = deque(state.get("history", []), maxlen=self.window)
        if self.stage not in self.bonuses:
            raise ValueError("Unknown curriculum stage")

    @classmethod
    def bonus(cls, stage, before, after, victory):
        a, b, win = cls.bonuses[stage]
        return ((a if before == 1 and after == 2 else 0.) +
                (b if before == 2 and after == 3 else 0.) +
                (win if victory else 0.))

    def observe(self, episode):
        if episode["truncated"] or episode["stage"] != self.stage:
            return
        passed = episode["act"] > self.stage if self.stage < 3 else episode["win"]
        self.history.append(int(bool(passed)))
        if (self.stage < 3 and len(self.history) == self.window
                and sum(self.history) >= self.thresholds[self.stage]):
            self.stage += 1
            self.history.clear()

    def restore_verified_window(self, episodes):
        """Migrate pre-guard runs without changing completed promotion decisions."""
        self.history.clear()
        for e in episodes:
            if e["stage"] != self.stage or e["truncated"]:
                continue
            cleared = set(range(1, e["act"] + int(bool(e["win"]))))
            observed = {f["act"] for f in e.get("fights", []) if f["room"] == "Boss"}
            if cleared <= observed:
                passed = e["act"] > self.stage if self.stage < 3 else e["win"]
                self.history.append(int(bool(passed)))

    def state(self):
        return dict(stage=self.stage, history=list(self.history))

    def metrics(self):
        return dict(stage=self.stage, successes=sum(self.history), games=len(self.history),
                    window=self.window, required=self.thresholds.get(self.stage))
