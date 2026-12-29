"""Train V7, then evaluate the frozen selection on fresh games."""
from pathlib import Path
import json
import subprocess
import sys
from .train import main as train,parser


def main():
    args=parser().parse_args()
    if not (args.run or args.resume) or not args.target_steps or not args.eval_every:
        raise SystemExit("Supply run or resume, target-steps, and eval-every")
    run=args.run if args.run else args.resume.parent
    train()
    if json.loads((run/"progress.json").read_text())["phase"]=="complete":
        subprocess.run([sys.executable,"-B","-u","-m","spirelab.holdout",str(run)],check=True)


if __name__=="__main__":
    main()
