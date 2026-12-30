"""Independently replay every tournament victory from the first action."""
import argparse
from pathlib import Path
from .verify_v8 import audit

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--count",type=int,default=1000)
    a=p.parse_args()
    audit(a.run,a.count,10)
