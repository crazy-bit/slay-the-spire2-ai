# SpirePilot Lab · 百万步实验与看板

[打开本机看板](http://127.0.0.1:8791/) · [V3 训练指南](TRAINING.md)

本次实验名为 `iron-a0-1m`。从第 40 轮的 20,480 步权重和优化器状态继续训练，保留原始实验。角色为铁甲战士，进阶 0。每轮有 8 路并行环境，各采样 64 步。目标是累计 1,000,000 个有效动作。训练器会完成最后一轮再停下，因此最多多出 511 步。

## 平时查看

网站每 5 秒读取本机新增日志。关闭网页不影响训练。Windows 重启后需要重新启动看板和未完成的训练。请在项目根目录的 PowerShell 中执行下列命令。如果程序已经在运行，无需再次启动。

```powershell
Set-Location 'F:\ai\hobby\SpirePilotLab'
.\.venv\Scripts\python.exe -B -m spirelab.monitor --port 8791
```

服务只监听本机，手动启动时请保留该窗口，按 Ctrl+C 可关闭它。右上角可切换实验、导出当前页面的 JSON。若想保存可交互的独立 HTML，请在另一个 PowerShell 窗口的工程根目录执行下列命令。使用新的输出文件名以免覆盖已有快照。

```powershell
.\.venv\Scripts\python.exe -B -m spirelab.export_dashboard --run iron-a0-1m "snapshot-$(Get-Date -Format yyyyMMdd-HHmmss).html"
```

## 暂停和续训

在项目根目录发出暂停请求。等待本轮更新和可能正在进行的评估结束，直到看板显示“已暂停”。暂停后模型保存在 `runs\iron-a0-1m\latest.pt`。

```powershell
New-Item -ItemType File -Path .\runs\iron-a0-1m\pause.request
```

确认训练进程已经退出后，可以在项目根目录归档暂停标记并继续训练。续训恢复权重、优化器、随机数状态和累计步数，未完成的对局会换新种子重开。训练期间请保持机器唤醒，避免更新游戏。已有存档要求游戏文件版本一致。

```powershell
$run = '.\runs\iron-a0-1m'
if (Test-Path "$run\pause.request") {
    Rename-Item -LiteralPath "$run\pause.request" -NewName "paused-$(Get-Date -Format yyyyMMdd-HHmmss).txt"
}
.\.venv\Scripts\python.exe -B -u -m spirelab.train --resume "$run\latest.pt" --target-steps 1000000 --eval-every 100000 --save-every 100 --device cpu
```

只有源码时，按照 README 和 TRAINING.md 构建环境、安装依赖。新训练可将上面命令中的 `--resume "$run\latest.pt"` 换成 `--run runs\new-experiment --envs 8 --horizon 64`，使用空目录从随机初始化开始。

## 如何读数据

- **训练总览** 展示训练时按概率选动作的结果。概览卡片显示全部正常结算对局的累计统计。曲线显示各轮原值和移动平均。预估时间根据近期速度计算，评估开销和其他负载会影响实际时间。
- **对局记录** 支持按种子、轮次与结果筛选。点击种子可查战斗。前 147 局没有逐战明细，掉血统计只使用有记录的战斗。掉血是相邻决策间可见生命下降量之和，包含主动消耗，同一步内的回复可抵消伤害。
- **模型评估** 每跨过 10 万步保存独立权重，用相同的 24 个种子选择最高分动作。第一幕通过按进入第二幕计，累计层数按每幕 17 层折算。训练和评估分别统计。样本较少，宜比较多个检查点和同一种子的表现。
- **运行性能** 展示 V2 基准、当前训练耗时和最近异常。引擎报错时终止该局并补充新种子，失败的动作会被剔除。超出步数上限的对局标为截断。二者都不会算成战败。
- **实验目录** 中 `progress.json` 提供进度和进程信息，`metrics.jsonl`、`episodes.jsonl`、`evaluations.jsonl`、`errors.jsonl` 分别记录轮次、对局、阶段评估和异常。`evaluation.json` 存放早期评估，`milestone-*.pt` 存放评估时的模型。
