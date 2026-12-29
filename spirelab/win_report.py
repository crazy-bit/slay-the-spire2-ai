"""Render a battle ledger from one complete non-practice training victory."""
from html import escape
from pathlib import Path
import argparse
import json


def render(row):
    if not row['win'] or row['truncated'] or 'start_floor' in row:
        raise ValueError('A full-game training victory is required')
    fights=row['fights']
    if {x['act'] for x in fights if x['room']=='Boss'}!={1,2,3}:
        raise ValueError('Missing boss record')
    cards=[]
    for act in range(1,4):
        group=[x for x in fights if x['act']==act]
        boss=next(x for x in group if x['room']=='Boss')
        blocks=[]
        for f in group:
            tag={'Boss':'首领','Elite':'精英'}.get(f['room'],'普通')
            blocks.append(f"""<div class="fight {f['room'] if f['room'] in ('Boss','Elite') else ''}">
             <span class="num">{f['floor']:02}</span><div><small>{tag} · {f['rounds']} 回合</small>
             <div>{escape(f['enemy'])}</div><div class="meter"><i style="width:{100*f['loss']/max(1,max(x['loss'] for x in fights)):.3f}%"></i></div></div>
             <strong>{f['loss']}</strong></div>""")
        cards.append(f"""<article><h2>第{'一二三'[act-1]}幕 <small>{len(group)} 场</small></h2>
        <p class="lead">首领战 {boss['rounds']} 回合 · 累计掉血 {boss['loss']}</p>
        {''.join(blocks)}</article>""")
    h=row['experts']
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>首次完整通关 · SpirePilot Lab</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#08121e;color:#eaf1f8;font:15px/1.55 system-ui,'Microsoft YaHei',sans-serif}}
    main{{max-width:1250px;margin:36px auto;padding:0 24px}}header,h2,.summary{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}}
    header{{letter-spacing:.12em;color:#62e5bf;font:bold 13px monospace;border-bottom:1px solid #233548;padding-bottom:20px}}
    h1{{font-size:clamp(26px,4vw,44px);letter-spacing:-.03em;margin:28px 0 6px}}h2{{margin:0;font-size:22px}}p,small,.num{{color:#9db2c8}}p{{margin:6px 0 18px}}
    small{{font-size:12px;font-weight:400}}.lead{{font-size:13px;color:#f1ca78}}.summary{{padding:20px 24px;background:#133433;border:1px solid #216055;border-radius:15px;margin:24px 0}}
    .summary b{{display:block;font:600 27px system-ui;color:#88f2cf}}.summary span{{color:#c0dcd6;font-size:13px}}section{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}}
    article{{background:#101f30;border:1px solid #26384d;padding:20px;border-radius:16px}}
    .fight{{display:grid;grid-template-columns:22px 1fr 30px;gap:12px;align-items:center;border-top:1px solid #26384d;padding:12px 0;font-size:14px}}
    .num,strong{{font:14px monospace}}strong{{text-align:right}}.meter{{height:4px;background:#21354a;margin-top:9px;border-radius:4px}}i{{display:block;height:100%;background:#72b7ff;border-radius:4px}}
    .Elite i{{background:#be96ff}}.Boss i{{background:#f1ca78}}.Boss,.Boss small{{color:#f1ca78}}footer{{color:#9db2c8;margin:22px 0;font-size:13px}}
    @media(max-width:850px){{section{{grid-template-columns:1fr}}main{{padding:0 14px}}.summary div{{min-width:40%}}}}
    </style><main><header><span>SPIREPILOT LAB　/　V7</span><span>{escape(row['seed'])}　·　UPDATE {row['update']}</span></header>
    <h1>铁甲战士 A0 · 首次完整通关</h1>
    <p>从第一幕开局，三幕首领战均有记录。训练过程中按概率采样动作。本页展示战斗统计，未保存逐步出牌顺序。</p>
    <div class="summary"><div><span>累计决策</span><b>{row['steps']}</b></div><div><span>战斗场次</span><b>{len(fights)}</b></div>
    <div><span>无伤战斗</span><b>{sum(f['loss']==0 for f in fights)}</b></div><div><span>结算生命值</span><b>{row['hp']}</b></div></div>
    <p>左侧为幕内楼层，右侧为战斗期间累计掉血。各幕使用同一比例尺。</p><section>{''.join(cards)}</section>
    <footer>战斗 {h['combat']} 步 · 构筑 {h['deck']} 步 · 路线 {h['route']} 步。掉血按相邻动作之间可见的生命值下降累计，治疗量不抵扣。同一步内的伤害和治疗可能相互抵消。</footer></main></html>"""


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with (a.run/"episodes.jsonl").open(encoding="utf8") as f:
        victory=next((r for r in map(json.loads,f) if r["win"] and not r["truncated"]),None)
    if not victory:
        p.error("No full victory in this run")
    with a.output.open("x",encoding="utf8") as f:
        f.write(render(victory))
