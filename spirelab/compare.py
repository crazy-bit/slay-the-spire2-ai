"""Build an offline comparison using identical, successfully finished seeds."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean


def read_reports(paths):
    result = []
    for path in paths:
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".jsonl":
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            items = data if isinstance(data, list) else [data]
        result.extend(items)
    return result


def match(reports):
    if len(reports) < 2:
        raise ValueError("At least two models are required")
    runs = []
    for r in reports:
        by_seed = {x["seed"]: x for x in r["runs"]}
        if len(by_seed) != len(r["runs"]):
            raise ValueError("Duplicate seed within one report")
        if runs and (by_seed.keys() != runs[0].keys() or
                     r["character"] != reports[0]["character"] or
                     r["ascension"] != reports[0]["ascension"]):
            raise ValueError("Seed set, character and difficulty must be identical")
        runs.append(by_seed)
    paired = [s for s in sorted(runs[0]) if all(d[s]["status"] == "finished" for d in runs)]
    if not paired:
        raise ValueError("No common completed episodes")
    return runs, paired


def floor(x):
    return 17*(x["act"]-1)+x["floor"]


def render(reports, labels):
    runs, paired = match(reports)
    if len(reports) != len(labels):
        raise ValueError("Provide a model label for each report")
    labels = [escape(s) for s in labels]
    n = len(paired)
    total = len(runs[0])
    def table(head, rows):
        columns = "".join(f"<th>{x}</th>" for x in head)
        body = "".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)
        return f'<div class="wrap"><table><thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div>'
    def percent(k):
        return f"{k}/{n} · {100*k/n:.1f}%"
    rows = []
    for label, d in zip(labels, runs):
        xs = [d[s] for s in paired]
        height = mean(map(floor, xs))
        score = f'<div class="bar" style="--w:{min(100,height/51*100):.1f}%">{height:.2f}</div>'
        rows.append([label, f"{sum(x['status']=='finished' for x in d.values())}/{total}",
                     score, percent(sum(x["act"]>1 for x in xs)), percent(sum(x["act"]>2 for x in xs)),
                     sum(bool(x.get("victory")) for x in xs)])
    main = table(["模型","正常结束","平均累计层数","通过第一幕","通过第二幕","整局获胜"], rows)
    details = []
    for s in sorted(runs[0]):
        cells = [escape(s), "计入" if s in paired else '<span class="warn">排除</span>']
        for d in runs:
            x = d[s]
            if x["status"]=="finished":
                cells.append(str(floor(x)) + (" ✓" if x.get("victory") else ""))
            else:
                cells.append('<span class="warn">'+("截断" if x["status"]=="truncated" else "异常")+'</span>')
        details.append(cells)
    detail = table(["种子","统计",*labels],details)
    first, last = runs[0], runs[-1]
    diff = [floor(last[s])-floor(first[s]) for s in paired]
    good, tie = sum(x>0 for x in diff), diff.count(0)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>模型对照 · SpirePilot Lab</title>
<style>
*{box-sizing:border-box}body{background:#0a101b;color:#e8eef8;font:15px/1.65 system-ui,sans-serif;margin:0}
main{width:min(1140px,94%);margin:44px auto}header{display:flex;align-items:center;justify-content:space-between;color:#68e1bc;font-weight:700}
h1{font-size:clamp(25px,4vw,38px);margin:24px 0 4px}h2{font-size:20px;margin:32px 0 12px}
p{color:#aabbd0;margin:6px 0 18px}.wrap{background:#111b2a;border:1px solid #23334a;overflow:auto;border-radius:13px}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:12px 18px;border-bottom:1px solid #23334a}th{color:#aabbd0;background:#162336;font-weight:500}
th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#1b283a}b{color:#67e0bd}
.bar{min-width:105px;border-radius:4px;padding:3px 8px;background:linear-gradient(to right,#1d5b57 var(--w),#19293e var(--w))}
.warn{color:#ffbe79}aside{background:#122d30;color:#d0efea;border-left:3px solid #63d8b1;padding:16px 18px;margin:20px 0;border-radius:5px}
</style><main>""" + f"""
<header><span>SPIREPILOT LAB</span><span>{escape(reports[0]['character'])} · A{reports[0]['ascension']}</span></header>
<h1>同一种子下，哪个模型走得更远？</h1>
<p>共测 {total} 个种子，{len(runs)} 个模型都完成了其中 <b>{n}</b> 个。表中“正常结束”按全部种子统计，成绩仅按这 {n} 个共同样本计算。</p>
{main}
<aside>从 {labels[0]} 到 {labels[-1]}，平均累计层数变化 <b>{mean(diff):+.2f}</b> 层。{good} 局走得更远，{tie} 局持平，{n-good-tie} 局退步。</aside>
<p>评估时选择分数最高的合法动作。每幕按 17 层折算，进入下一幕才算通过。异常或截断的种子整行剔除。小样本结果仅供本轮比较。</p>
<h2>逐局累计层数</h2>{detail}
</main></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",type=Path,nargs="+")
    parser.add_argument("--labels",nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.suffix.lower()!=".html":
        parser.error("Choose a new .html file")
    page=render(read_reports(args.paths),args.labels)
    with args.output.open("x",encoding="utf8") as f:
        f.write(page)
