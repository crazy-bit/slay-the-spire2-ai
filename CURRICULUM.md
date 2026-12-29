# SpirePilot Lab V4 · 课程学习

[本机 V4 看板](http://127.0.0.1:8791/?run=iron-a0-v4) · [本机 V3 看板](http://127.0.0.1:8791/?run=iron-a0-1m) · [V3 环境与训练](TRAINING.md)

## 训练设置

V3 在 10 万至 90 万步的 9 个检查点中，200,185 步模型在原有 24 个种子上平均走得最远，正常结束 23 局，其中 11 局进入第二幕。V4 继承该模型的权重，重新初始化优化器，独立计步。训练角色为铁甲战士，进阶 0，8 路 CPU 并行，每路采样 64 步，学习率从 0.0003 降到 0.0001。首轮试验目标为新增 100,000 步，每 50,000 步评估一次，完成整轮后停下。

每一局都从开局开始，允许走到最终结局。游戏规则、敌人和卡牌均由本机安装的游戏提供。课程只改变 PPO 所收到的额外奖励。原始奖励保留，额外奖励如下。

| 当前目标 | 进入第二幕 | 进入第三幕 | 整局获胜 | 晋级条件 |
| --- | ---: | ---: | ---: | --- |
| 过第一幕 | +1.2 | +1.0 | +2.0 | 最近 100 局至少 20 局进入第二幕 |
| 过第二幕 | +0.4 | +2.0 | +2.0 | 最近 100 局至少 5 局进入第三幕 |
| 整局获胜 | +0.4 | +0.8 | +4.0 | 保持本阶段 |

一次跨幕只奖励一次。课程在每局开始时确定。晋级后，正在打的旧阶段对局仍按原奖励结算，且不会计入新阶段。晋级无需重置权重，重新收集该阶段 100 局后才会判断下一次晋级。暂停后重开未结束的对局，恢复已结算的课程窗口。奖励和阈值均为首轮实验参数，尚未证明最优。

## 如何判断模型是否进步

训练时随机采样动作。晋级使用按当前阶段统计的训练局。模型评估时始终选择分数最高的合法动作，不影响训练奖励和晋级。固定评估包含 32 个种子，从 V4VAL00000 到 V4VAL00031。训练种子以 V4T 开头，V3 原有评估种子以 V3EVAL 开头。首次在 V4 验证组评估起点模型时，正常结束 29 局，9 局通过首幕，平均到达 19.14 层，3 局出现引擎异常。

请看“模型评估”页中的“同种子比较”。它只使用起点和最新模型都正常结算的种子。另有所有阶段的逐局表。累计楼层按每幕 17 层折算。固定评估样本有限，无法据此断言对所有新种子都更强。V4 同时改变了奖励、学习率和优化器状态，无法单独归因于课程学习。

训练器会丢弃引擎报错的动作并换新种子。连续三次动作响应超过或等于 2.5 秒时也会结束异常环境。超时、引擎报错和达到步数上限都不算战败，可能影响可评估样本的分布。V3 的 90 万步评估有一局执行 70 多分钟后人工停止，仅当局标为异常。随后修复了无渲染环境缺少的 Vector2I.One 属性，并加入慢动作保护。

## 复测与历史数据说明

V4 首轮训练到 83,444 步时，复跑发现帝王蟹战斗会因环境缺少 CanvasItem.SetVisible 而初始化失败，个别对局直接获得战斗奖励。已补全接口。环境现在会检查是否实际收到对应幕的 Boss 战出牌决策。缺少决策的跨幕和结局将作为异常处理。

原始训练记录保留。看板将有逐战记录却缺少对应首领战的跨幕局标为“待核实”，排除在有效局、胜率和首领统计之外。V3 有 11 局，V4 有 3 局。V3 最早的 147 局未收集逐战明细，无法追溯。恢复 V4 时已按核实过的记录重算当前课程窗口。此前梯度更新未回滚，训练参数可能受到异常样本影响。

V3 百万步的原种子评估及 V4 对照报告使用的各检查点均在修复后评估。V3 早期历史曲线仍为原始评估，跨版本对照请使用独立的 32 种子报告。本机原始评估备份位于 reports/pre-boss-guard。历史权重来自不同时间的环境，复现实验请以相同配置与固定种子的评测为准。

## 复现实验

从源码开始时，请先按 README 和 TRAINING.md 准备本机游戏环境与依赖。以下命令在工程根目录的 PowerShell 运行。使用新的实验目录。模型包中的 `runs\iron-a0-v4\initial.pt` 是该实验的起始权重，原实验选用的 V3 文件如下。

```powershell
$python = '.\.venv\Scripts\python.exe'
$origin = '.\runs\iron-a0-1m\milestone-0200185.pt'
& $python -B -u -m spirelab.train --run runs\iron-a0-v4-new --init-from $origin --curriculum --target-steps 100000 --eval-every 50000 --save-every 50 --device cpu --threads 3 --lr 0.0001
```

可在另一个窗口为新实验建立第 0 步基线。评估出现异常局时命令会在写出文件后返回非零状态，请查看完成局数与异常详情。

```powershell
.\.venv\Scripts\python.exe -B -m spirelab.evaluate runs\iron-a0-v4-new\initial.pt --suite V4VAL --episodes 32 --workers 4 --output runs\iron-a0-v4-new\evaluation.json
```

## 生成可复查的对照报告

对照报告比较 V3 起点、V3 约 30 万步、V3 百万步、V4 新增 5 万步和新增 10 万步。V3 的两个对照检查点已用 V4 的 32 个验证种子重新运行。比较脚本拒绝混用不同种子、角色和进阶等级。只要有模型在某个种子异常或截断，该种子就会从整个对照表的成绩计算中剔除。因此报告数字可能与看板的两两配对或各模型单独统计不同。

下方命令使用本机训练记录或模型包中的同名文件。在项目根目录运行，输出路径需要是新的 HTML 文件。训练日志中 V4 步数仅计入本次新增步数。

~~~powershell
.\.venv\Scripts\python.exe -B -m spirelab.compare runs\iron-a0-v4\evaluation.json reports\v4val-milestone-0300014.json reports\v4val-milestone-1000363.json runs\iron-a0-v4\evaluations.jsonl --labels "V3 20 万步" "V3 30 万步" "V3 100 万步" "V4 新增 5 万步" "V4 新增 10 万步" --output comparison.html
~~~

## 运行和恢复

关闭网页不会停止训练。需要暂停时，在当前实验目录创建 `pause.request`，等待状态变为“已暂停”。在训练进程退出后归档标记，再从 `latest.pt` 续训。已完成目标时，相同目标不会再训练。续训命令中的目标指本实验的累计步数。

```powershell
$run = '.\runs\iron-a0-v4'
New-Item -ItemType File -Path "$run\pause.request"
```

```powershell
$run = '.\runs\iron-a0-v4'
if (Test-Path "$run\pause.request") {
    Rename-Item -LiteralPath "$run\pause.request" -NewName "paused-$(Get-Date -Format yyyyMMdd-HHmmss).txt"
}
.\.venv\Scripts\python.exe -B -u -m spirelab.train --resume "$run\latest.pt" --target-steps 100000 --eval-every 50000 --save-every 50 --device cpu --threads 3
```

如看板没有运行，可使用以下命令启动。训练和看板互相独立。

```powershell
.\.venv\Scripts\python.exe -B -m spirelab.monitor --port 8791
```
