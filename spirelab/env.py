"""One isolated .NET rules process per live episode, batched via Python."""
import json
import os
import queue
import shutil
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .actions import candidates

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT/"engine/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
ROLES = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")


class HostError(RuntimeError):
    pass


def _read(pipe, inbox, logs):
    try:
        for line in pipe:
            if inbox is not None and line.startswith("{"):
                inbox.put(line)
            else:
                logs.append(line.rstrip()[:500])
    finally:
        if inbox is not None:
            inbox.put(None)


class Env:
    def __init__(self, character="Ironclad", ascension=0, timeout=20, max_steps=3000,
                 game_bin=None, lang="en"):
        if character not in ROLES or not 0 <= ascension <= 10 or lang not in ("en", "zh"):
            raise ValueError("Invalid character, ascension or language")
        if timeout <= 0 or max_steps < 1:
            raise ValueError("Timeout and step limit must be positive")
        self.character, self.ascension, self.lang = character, ascension, lang
        self.timeout, self.max_steps = timeout, max_steps
        self.lib = game_bin or os.getenv("SPIRELAB_BIN")
        self.proc, self.state, self.actions = None, None, []
        self.logs = deque(maxlen=28)
        self.threads = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        p, self.proc = self.proc, None
        self.actions = []
        if p is None:
            return
        # Closing stdin stops the private host without writing a save file.
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=0.8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        for t in self.threads:
            t.join(timeout=1)
        p.stdout.close()
        p.stderr.close()
        self.threads = []

    def _receive(self):
        try:
            line = self.inbox.get(timeout=self.timeout)
        except queue.Empty:
            raise HostError(f"timeout ({self.timeout}s)") from None
        if line is None:
            raise HostError(f"host stopped: {self.proc.poll()}")
        try:
            r = json.loads(line)
        except ValueError as e:
            raise HostError("invalid host response") from e
        if r.get("type") == "error" or r.get("error_code"):
            raise HostError(str(r.get("message") or r.get("error_code") or r)[:500])
        return r

    def _request(self, data):
        try:
            self.proc.stdin.write(json.dumps(data, ensure_ascii=True)+"\n")
            self.proc.stdin.flush()
            return self._receive()
        except (OSError, HostError) as e:
            self._fail(e)

    def _fail(self, error):
        self.close()
        raise HostError(f"seed={self.seed} step={self.steps}: {error}\n" +
                        "\n".join(list(self.logs)[-5:])) from error

    def _accept(self, response):
        self.state = response
        if response.get("type") != "decision" or not response.get("decision"):
            self._fail(HostError(f"unexpected response {str(response)[:250]}"))
        self.actions = candidates(response)
        if not self.actions and response["decision"] != "game_over":
            self._fail(HostError(f"no supported action for {response['decision']}"))
        return response

    def reset(self, seed):
        self.close()
        self.seed, self.steps, self.state = str(seed), 0, None
        if not self.seed.strip():
            raise ValueError("Specify a nonempty seed")
        config = ROOT/"local.json"
        lib = self.lib or (json.loads(config.read_text(encoding="utf-8-sig"))["bin"]
                           if config.exists() else None)
        if not HOST.is_file() or not lib or not (Path(lib)/"sts2.dll").is_file():
            raise FileNotFoundError("Run python setup_lab.py --game <installation directory>")
        path = str(Path(lib).resolve())
        env = dict(os.environ, STS2_LIB=path, STS2_GAME_DIR=path,
                   DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_PROCESSOR_COUNT="2")
        self.inbox = queue.Queue()
        self.logs.clear()
        self.proc = subprocess.Popen([shutil.which("dotnet") or "dotnet", str(HOST)],
            cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for pipe, inbox in ((self.proc.stdout, self.inbox), (self.proc.stderr, None)):
                thread = threading.Thread(target=_read, args=(pipe, inbox, self.logs), daemon=True)
                thread.start()
                self.threads.append(thread)
            if self._receive().get("type") != "ready":
                raise HostError("host not ready")
            return self._accept(self._request(dict(cmd="start_run", character=self.character,
                ascension=self.ascension, seed=self.seed, lang=self.lang)))
        except BaseException:
            self.close()
            raise

    def validate(self, index):
        if not self.proc or not self.actions:
            raise RuntimeError("Call reset(seed) before stepping a closed or finished episode")
        if type(index) is not int or not 0 <= index < len(self.actions):
            raise ValueError(f"Action index outside [0, {len(self.actions)})")

    def step(self, index):
        self.validate(index)
        action = self.actions[index]
        self.steps += 1
        state = self._accept(self._request(dict(cmd="action", **action)))
        terminal = state["decision"] == "game_over"
        truncated = not terminal and self.steps >= self.max_steps
        reward = (1.0 if state.get("victory") else -1.0) if terminal else 0.0
        info = dict(seed=self.seed, steps=self.steps, action=action, pid=self.proc.pid)
        if terminal or truncated:
            self.actions = []
        return state, reward, terminal, truncated, info

    def map(self):
        if not self.proc:
            raise RuntimeError("Call reset first")
        return self._request({"cmd":"get_map"})


class VectorEnv:
    """Fixed slots. reset_at resets only chosen slots. None parks a slot for one step."""
    def __init__(self, n, **kwargs):
        if n < 1:
            raise ValueError("n must be positive")
        self.envs = [Env(**kwargs) for _ in range(n)]
        self.pool = ThreadPoolExecutor(max_workers=n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _batch(self, tasks):
        futures = [self.pool.submit(fn, arg) if fn else None for fn, arg in tasks]
        try:
            return [f.result() if f else None for f in futures]
        except BaseException:
            self.close()
            raise

    def reset(self, seeds):
        if len(seeds) != len(self.envs):
            raise ValueError("One seed per slot required")
        return self._batch([(e.reset, seed) for e, seed in zip(self.envs, seeds)])

    def reset_at(self, slots):
        if not set(slots).issubset(range(len(self.envs))):
            raise IndexError("Unknown slot")
        return self._batch([(e.reset, slots[i]) if i in slots else (None, None)
                            for i, e in enumerate(self.envs)])

    def step(self, indices):
        if len(indices) != len(self.envs):
            raise ValueError("One action or None per slot required")
        for e, i in zip(self.envs, indices):
            if i is not None:
                e.validate(i)
        return self._batch([(e.step, i) if i is not None else (None, None)
                            for e, i in zip(self.envs, indices)])

    def close(self):
        self.pool.shutdown(wait=True)
        for e in self.envs:
            e.close()
