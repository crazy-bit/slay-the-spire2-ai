"""Windows launcher for training, evaluation and replay with live Codex usage checks."""
import argparse
import os
from pathlib import Path
import msvcrt
import subprocess
import sys
import threading
from .v13_meter import check

TASKS={
    "train":[["spirelab.v14_train"]],
    "tune":[["spirelab.v14_eval","tune"]],
    "test":[["spirelab.v14_eval","test"],["spirelab.verify_v14"]],
    "verify":[["spirelab.verify_v14"]],
    "all":[["spirelab.v14_train"],["spirelab.v14_eval","both"],["spirelab.verify_v14"]],
}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=TASKS)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    monitor=root/"runs"/"v14-monitor"
    monitor.mkdir(parents=True,exist_ok=True)
    os.environ["SPIRELAB_ALLOWANCE"]=str(monitor/"usage.json")
    with (monitor/"pipeline.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        stop=threading.Event()
        def watch():
            while not stop.wait(55):
                try:
                    if check()<50:
                        stop.set()
                        return
                except Exception as exc:
                    print("No new quota reading",type(exc).__name__,flush=True)
        if check()<50: return 50
        threading.Thread(target=watch,daemon=True).start()
        try:
            for cmd in TASKS[args.task]:
                if stop.is_set(): return 50
                if (monitor/"STOP").exists(): return 1
                result=subprocess.run([sys.executable,"-B","-u","-m",*cmd])
                if stop.is_set(): return 50
                if result.returncode: return result.returncode
        finally:
            stop.set()
    return 0


if __name__=="__main__":
    sys.exit(main())

