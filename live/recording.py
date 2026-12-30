"""Record only the local game's HWND. No desktop or audio input."""
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import re
import subprocess
import threading
import time

FPS = 20
ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "runs" / "recordings"


def game_window():
    """Never fall back to a screen, a title substring, or the foreground app."""
    game = Path(json.loads((ROOT / "local.json").read_text(encoding="utf-8-sig"))["bin"]).parent / "SlayTheSpire2.exe"
    user, kernel = ct.windll.user32, ct.windll.kernel32
    kernel.OpenProcess.restype = wt.HANDLE
    windows = []

    @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        hwnd = wt.HWND(hwnd)
        if not user.IsWindowVisible(hwnd):
            return True
        pid = wt.DWORD()
        user.GetWindowThreadProcessId(hwnd, ct.byref(pid))
        handle = kernel.OpenProcess(0x1000, False, pid.value)
        if not handle:
            return True
        try:
            buf, size = ct.create_unicode_buffer(32768), wt.DWORD(32768)
            if kernel.QueryFullProcessImageNameW(wt.HANDLE(handle), 0, buf, ct.byref(size)) and Path(buf.value) == game:
                rect = wt.RECT()
                if user.GetClientRect(hwnd, ct.byref(rect)) and rect.right >= 320 and rect.bottom >= 180:
                    windows.append(hwnd.value)
        finally:
            kernel.CloseHandle(wt.HANDLE(handle))
        return True

    user.EnumWindows(visit, 0)
    if len(windows) != 1:
        raise RuntimeError("Expected exactly one visible SlayTheSpire2.exe game window")
    return windows[0]


def client_area(hwnd, width, height):
    """Use the game's client rect only if the capture includes the OS frame."""
    hwnd = wt.HWND(hwnd)
    user = ct.windll.user32
    rect, client, origin = wt.RECT(), wt.RECT(), wt.POINT()
    user.SetThreadDpiAwarenessContext.restype = ct.c_void_p
    previous = user.SetThreadDpiAwarenessContext(ct.c_void_p(-4))
    try:
        ok = (ct.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ct.byref(rect), ct.sizeof(rect)) == 0
            and user.GetClientRect(hwnd, ct.byref(client)) and user.ClientToScreen(hwnd, ct.byref(origin))
            and (width, height) == (rect.right-rect.left, rect.bottom-rect.top))
    finally:
        if previous:
            user.SetThreadDpiAwarenessContext(ct.c_void_p(previous))
    if ok:
        x, y = origin.x-rect.left, origin.y-rect.top
        if 0 <= x <= width-client.right and 0 <= y <= height-client.bottom and client.bottom > 0 and client.right > 0:
            return x, y, client.right, client.bottom
    return 0, 0, width, height


class Recording:
    def __init__(self, snapshot):
        from windows_capture import WindowsCapture
        from imageio_ffmpeg import get_ffmpeg_exe
        import cv2
        self.cv = cv2
        self.ffmpeg = get_ffmpeg_exe()
        self.hwnd = game_window()
        self.session = snapshot["session"]
        if not re.fullmatch("[a-f0-9]{32}", self.session):
            raise ValueError("invalid game session")
        self.path = LIBRARY / self.session
        self.path.mkdir(parents=True, exist_ok=False)
        self.meta = dict(model="V14", character="铁甲战士", ascension=0, seed=snapshot["seed"],
                         chapters=[], fps=FPS, started=time.time(), actions=0)
        self.stop_event = threading.Event()
        self.closed = threading.Event()
        self.ready = threading.Event()
        self.frame = None
        self.frames = 0
        self.error = None
        self.poster = False
        self.combat_cover = False
        self.stream = WindowsCapture(window_hwnd=self.hwnd, cursor_capture=False,
                                     minimum_update_interval=40)
        size = None
        last = 0

        @self.stream.event
        def on_frame_arrived(frame, capture_control):
            nonlocal size, roi, last
            now = time.monotonic()
            if now-last < 0.033 or self.stop_event.is_set():
                return
            last = now
            if size != (frame.width, frame.height):
                size = frame.width, frame.height
                roi = client_area(self.hwnd, *size)
            x, y, w, h = roi
            # Native frame memory is valid only in this callback.
            self.frame = frame.frame_buffer[y:y+h, x:x+w].copy()
            self.ready.set()

        @self.stream.event
        def on_closed():
            self.closed.set()

        roi = None
        self.control = self.stream.start_free_threaded()
        if not self.ready.wait(8):
            self.control.stop()
            raise RuntimeError("No frames received from the game")
        h, w = self.frame.shape[:2]
        scale = min(1280/w, 720/h, 1.)
        self.size = (max(2, round(w*scale/2)*2), max(2, round(h*scale/2)*2))
        self.meta.update(width=self.size[0], height=self.size[1], started=time.time())
        self.start = time.monotonic()
        self.thread = threading.Thread(target=self.encode, name="game-video", daemon=True)
        self.thread.start()
        print("Recording", self.path, self.size, flush=True)

    def observe(self, snapshot):
        if snapshot["session"] != self.session:
            raise RuntimeError("Session changed")
        s = snapshot["s"]
        ctx = s["context"]
        p = s["player"]
        self.meta.update(floor=ctx["total"], act=ctx["act"], hp=p["hp"], maxHp=p["max_hp"], gold=p["gold"])
        chapters = self.meta["chapters"]
        if not chapters or chapters[-1]["floor"] != ctx["total"]:
            chapters.append(dict(at=round(time.monotonic()-self.start, 2) if chapters else 0,
                                 floor=ctx["total"], act=ctx["act"], room=ctx["room_type"], hp=p["hp"]))
        if s["decision"] == "combat_play" and not self.poster:
            self.poster = True

    def encode(self):
        w, h = self.size
        command = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                   "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}", "-framerate", str(FPS),
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-threads", "4", "-preset", "veryfast", "-crf", "21", "-g", str(2*FPS),
                   "-movflags", "+faststart", str(self.path/"encoding.mp4")]
        try:
            with (self.path/"encoder.log").open("wb") as log, subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW) as encoder:
                try:
                    while not self.stop_event.is_set():
                        wait = self.start + self.frames/FPS - time.monotonic()
                        if wait > 0 and self.stop_event.wait(wait):
                            break
                        frame = self.frame
                        if frame.shape[:2] != (h, w):
                            frame = self.cv.resize(frame, (w, h), interpolation=self.cv.INTER_AREA)
                        if self.frames == 0 or (self.poster and not self.combat_cover):
                            self.cv.imencode(".jpg", self.cv.resize(frame, (w//2, h//2)))[1].tofile(str(self.path/"cover.jpg"))
                            if self.poster:
                                self.combat_cover = True
                        encoder.stdin.write(memoryview(frame))
                        self.frames += 1
                        if time.monotonic()-self.start-self.frames/FPS > 8:
                            raise RuntimeError("Video encoder cannot keep up")
                finally:
                    encoder.stdin.close()
                    if encoder.wait(timeout=60):
                        raise RuntimeError("FFmpeg failed, see encoder.log")
        except Exception as exc:
            self.error = str(exc)
            print("Recording stopped:", self.error, flush=True)

    def finish(self, status="stopped"):
        self.stop_event.set()
        try:
            if not self.control.is_finished():
                self.control.stop()
        finally:
            self.thread.join(65)
        if self.thread.is_alive() or self.frames == 0 or self.error:
            print("Recording not published:", self.error or "no completed video", flush=True)
            return
        movie = self.path/"game.mp4"
        (self.path/"encoding.mp4").replace(movie)
        self.meta.update(status=status, duration=round(self.frames/FPS, 2), size=movie.stat().st_size)
        temp = self.path/"record.tmp"
        temp.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf8")
        temp.replace(self.path/"record.json")
        print("Saved", movie, flush=True)
