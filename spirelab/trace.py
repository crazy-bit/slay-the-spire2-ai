"""Record one headless game and score the same choices with its predecessor."""
import argparse
from pathlib import Path
import json
import torch

from .env import Env, HostError
from .rl.ppo import Policy, collate, observe
from .rl.hierarchy import role_id, ROLES
from .rl.features import incoming
from .train import load, game_info
from .rl.lookahead import plan


def display(c):
    return str(c.get("name") or c.get("title") or c.get("option_id") or
               c.get("id") or c.get("text_key") or c.get("type") or "选项")[:90]


def label(s, a):
    op, args = a["action"], a["args"]
    if op == "play_card":
        index = args["card_index"]
        text = f'打出 {display(s["hand"][index])} · 手牌 {index+1}'
    elif op == "select_map_node":
        c = next(x for x in s["choices"] if x["col"]==args["col"] and x["row"]==args["row"])
        text = f'前往 {display(c)} · 第 {c["col"]+1} 列'
    elif op == "choose_option":
        i = args["option_index"]
        text = f'选项 {i+1} · ' + display(next(x for x in s["options"] if x["index"]==i))
    elif op == "select_card_reward":
        text = "拿取 " + display(s["cards"][args["card_index"]])
    elif op == "select_cards":
        text = "选择 " + " + ".join(display(s["cards"][int(i)]) for i in args["indices"].split(","))
    elif op == "select_bundle":
        text = "选择 " + " + ".join(map(display,s["bundles"][args["bundle_index"]]["cards"]))
    elif op.startswith("buy_"):
        k = op[4:]
        text = "购买 " + display(s[k+"s"][args[k+"_index"]])
    elif op == "use_potion":
        text = "使用 " + display(next(x for x in s["player"]["potions"] if x["index"]==args["potion_index"]))
    else:
        text = dict(end_turn="结束回合",leave_room="离开房间",remove_card="移除卡牌",
                    skip_card_reward="跳过奖励",skip_select="跳过选择").get(op,op)
    if "target_index" in args:
        i=args["target_index"]
        text += f' → {display(s["enemies"][i])} #{i+1}'
    return text


def policy(path, hierarchical):
    state = load(path)
    if state["game"] != game_info() or bool(state["spec"].get("hierarchical")) != hierarchical:
        raise ValueError("Incompatible version or policy")
    model = Policy(**state["spec"])
    model.load_state_dict(state["model"])
    return model.eval(),state


def scores(model, state, actions):
    obs=observe(state,actions,model.hierarchical)
    logits,_=model(*collate([obs],"cpu"))
    return logits[0].softmax(-1).tolist()


@torch.no_grad()
def trace(checkpoint, baseline, seed, search=False):
    new,spec=policy(checkpoint, True)
    practice=bool(spec["config"].get("practice"))
    old,origin=policy(baseline, practice)
    cfg=spec["config"]
    if any(cfg[k]!=origin["config"][k] for k in ("character","ascension")):
        raise ValueError("Different character or difficulty")
    endgame=bool(cfg.get("endgame"))
    if search and not endgame:
        raise ValueError("Search replays require V7")
    report=dict(seed=seed,rows=[],steps=spec["steps"],baseline=origin["steps"],
                version=7 if endgame else 6 if practice else 5,search=search)
    with Env(cfg["character"],cfg["ascension"],max_steps=cfg["limit"]) as e:
        s=e.reset(seed)
        while True:
            actions=e.actions
            a=scores(new,s,actions)
            b=scores(old,s,actions)
            pick=max(range(len(a)),key=a.__getitem__)
            why=None
            if search:
                pick,why=plan(s,actions,pick)
            other=max(range(len(b)),key=b.__getitem__)
            c=s["context"]
            foes=s.get("enemies") or []
            row=dict(i=e.steps+1,role=ROLES[role_id(s)],act=c["act"],floor=c["floor"],
                     room=c.get("room_type"),round=s.get("round"),hp=s["player"]["hp"],
                     block=s["player"].get("block",0),energy=s.get("energy"),gold=s["player"]["gold"],
                     foes=[dict(name=display(x),hp=x["hp"],attack=incoming(x)) for x in foes],
                     actions=[label(s,x) for x in actions],a=a,b=b,pick=pick,other=other,plan=why)
            try:
                s,_,end,limit,_=e.step(pick)
            except HostError as exc:
                report.update(result="引擎异常",error=str(exc).splitlines()[0])
                break
            row["after"]=s["player"]["hp"]
            report["rows"].append(row)
            if end or limit:
                report.update(result="截断" if limit else "通关" if s.get("victory") else "战败",
                              act=s["context"]["act"],floor=s["context"]["floor"])
                break
    return report


def render(report):
    template=(Path(__file__).resolve().parents[1]/"dashboard"/"trace.html").read_text(encoding="utf8")
    if report.get("version")==6:
        template=template.replace("V5","V6").replace("V4","V5")
    if report.get("version")==7:
        template=template.replace("V5","V7").replace("V4","V6")
        if report.get("search"):
            template=template.replace("V7 选择得分最高的动作并推进对局。","V7 根据策略和前瞻搜索推进对局。条形图显示搜索前的模型偏好。")
    text=json.dumps(report,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    return template.replace("__REPORT__",text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--search",action="store_true")
    p.add_argument("--seed",default="V5VAL00000")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.suffix!=".html" or args.output.exists():
        p.error("Use a new .html file")
    torch.set_num_threads(2)
    report=trace(args.checkpoint,args.baseline,args.seed,args.search)
    if not report["rows"]:
        raise RuntimeError(report.get("error","No actions"))
    with args.output.open("x",encoding="utf8") as f:
        f.write(render(report))
    print({k:v for k,v in report.items() if k!="rows"})
    print("decisions",len(report["rows"]),"different",sum(x["pick"]!=x["other"] for x in report["rows"]))


if __name__=="__main__":
    main()
