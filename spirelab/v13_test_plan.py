"""Register a fixed, paired, two-route evaluation before opening any holdout seed."""
from hashlib import sha256
from pathlib import Path
from .v13_eval import read,RUN,save
from .v11_policy import Guard
import json

def register():
    Guard()(True)
    weights=[read(RUN/f"train{i}"/"checkpoint.json")["champion"] for i in range(2)]
    files=["v13_policy","v12_policy","v11_policy","v10_agent","v13_rollout","v13_eval","env"]
    hashes={name:sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest() for name in files}
    plan=dict(weights=weights,hashes=hashes,source=["train0","train1"],count=1000,prefix="L13TEST",
              greedy=0,stop_on_first_verified_win=True,required_search=30,required_repeated_plain=2)
    path=RUN/"test-config.json"
    if path.exists():
        if read(path)!=plan: raise ValueError("Policy or source has changed")
        return
    if (RUN/"test").exists(): raise ValueError("Register before test")
    expected={f"L13TEST{i:05}" for i in range(1000)}
    for version in (11,12,13):
        for p in (RUN.parent/f"iron-a0-v{version}").rglob("games.jsonl"):
            with p.open(encoding="utf8") as f:
                if any(json.loads(x)["seed"] in expected for x in f): raise ValueError("Seed leak")
    save(path,plan)

if __name__=="__main__": register()

