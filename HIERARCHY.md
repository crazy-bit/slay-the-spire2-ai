# V5 分层 PPO · 铁甲战士 A0

[训练看板](http://127.0.0.1:8791/?run=iron-a0-v5) · [同种子评估](http://127.0.0.1:8791/?run=iron-a0-v5#evaluation) · [上一版课程学习](CURRICULUM.md)

## 同一个模型如何分工

V5 的 Transformer 将局面、手牌、敌人、卡组和合法动作编码成共享特征。每次根据游戏给出的决策类型，选择一组独立的 Actor 和 Critic。Actor 给可执行动作打分，Critic 估算未来收益。分工规则写在 `spirelab/rl/hierarchy.py`，训练出的参数决定各模块选哪个动作。当前版本没有额外训练一个选择模块的上层策略。

| 模块 | 引擎决策 | 负责内容 |
|---|---|---|
| 战斗 | combat_play，战斗中的 card_select | 出牌、目标、药水、战斗中选牌、结束回合 |
| 构筑 | card_reward，bundle_select，shop，其余 card_select | 领取或跳过奖励、购买、删牌、升级时的目标卡牌 |
| 路线 | map_select，event_choice，rest_site | 选择下一节点、事件选项、营火恢复或升级 |

例如在营火，先由路线模块选择升级或恢复。选择升级后，构筑模块挑选目标牌。商店决策只覆盖环境在该步提供的合法商品与操作。模型无法自由查看未来抽牌顺序。

## 奖励如何传回去

三个模块共同优化完整对局。战斗每一步都使用 GAE，路线和构筑则在下次轮到同一模块时才把轨迹衰减系数 λ 乘进去。两次路线选择之间即使打了几十张牌，期间的奖励也只按实际动作数乘以折扣 γ。遇到终局、异常和采样窗口末端时停止传播。非终局截断用边界状态的价值估计补足收益。每轮最多看到 128 步，超出窗口的依赖仍需依靠 Critic。

训练保留 V4 的课程奖励，从第二阶段开始，清空晋级计数。最近 100 个正常结算的训练局至少有 5 个进入第三幕才晋级。评估局不参与晋级。各模块有至少 8 条样本时分别标准化优势。损失按模块样本占比的平方根倒数加权，上限为 3，再归一到平均权重 1。这样可以减轻战斗样本占比过高的问题。

## 首轮配置与比较口径

- 从本机 V4 的 `iron-a0-v4/latest.pt` 复制共享编码器，把原先一组 Actor 和 Critic 复制为三组独立参数，重新初始化优化器。继承 V4 权重也继承了它的历史训练局限，参见上方说明。
- 参数量 1,125,606。共享编码器学习率 0.0000125，三个模块学习率 0.00005。γ 为 0.995，λ 为 0.95，PPO 裁剪为 0.2。每轮 8 路环境各 128 步，最多优化 3 轮，小批量 64。
- 目标为新增 50,000 个有效动作，完成最后一轮后才停止。训练种子以 V5T 开头。对照使用独立的 V5VAL00000 至 V5VAL00063，每局选择得分最高的合法动作。完整对照只统计两版都正常结束的种子。平均累计楼层按每幕 17 层折算。引擎异常和截断不算战败，剔除这些样本仍可能产生偏差。
- 训练与评估采用不同的动作选择方式。训练时按概率采样。历史训练的首幕通过率和固定种子评估不可直接比较。这次同时改变了结构、步数、采样长度和学习率，无法单独归因于分层结构。
- 单局回放使用首个验证种子。V5 控制游戏，V4 在每个相同状态下给出对照分数。偏好百分比来自合法动作上的 softmax。V4 在此处没有实际执行动作，无法推断选另一张牌会导致什么结局。

## 本地使用

工程根目录为 `F:\ai\hobby\SpirePilotLab`。源码包需要先按 README 和 TRAINING.md 准备自己的游戏安装与 Python 依赖。建议把模型包解压到新工程根目录，保留现有运行目录。模型包内 `reference-v4/100335.pt` 提供 V4 对照权重。在本机现有工程中直接使用下列路径。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$v4 = '.\runs\iron-a0-v4\latest.pt'
$v5 = '.\runs\iron-a0-v5'
& $py -B -m spirelab.monitor --port 8791
~~~

如果看板已启动，直接使用页面链接即可。以下命令在另一个窗口运行，先设置上述三个变量。只使用模型包时将 `$v4` 改为 `'.\reference-v4\100335.pt'`。

### 生成逐步回放

~~~powershell
& $py -B -m spirelab.trace "$v5\latest.pt" --baseline $v4 --seed V5VAL00000 --output replay.html
~~~

### 从现有报告生成对比，或从头复测

~~~powershell
& $py -B -m spirelab.compare "$v5\evaluation.json" "$v5\evaluations.jsonl" --labels "V4" "V5" --output comparison.html
& $py -B -m spirelab.evaluate $v4 "$v5\latest.pt" --suite V5VAL --episodes 64 --workers 8 --output reports\v5-rerun.json
~~~

第一行适用于首轮只包含起点和最终两个检查点的日志。复测有异常局时评估工具会先写报告，再以非零状态退出。不要把额外复测写入原训练目录的 evaluation.json，以免覆盖起点评估。

### 在新目录复现实验

~~~powershell
& $py -B -u -m spirelab.train --run runs\iron-a0-v5-new --hierarchical --curriculum --init-from $v4 --device cpu --threads 4 --target-steps 50000 --eval-every 50000 --save-every 25 --horizon 128 --lr 0.00005
& $py -B -m spirelab.evaluate runs\iron-a0-v5-new\initial.pt --suite V5VAL --episodes 64 --workers 8 --output runs\iron-a0-v5-new\evaluation.json
~~~

如需接着训练至本实验累计 10 万步，可使用以下命令。它会继续写原 V5 目录，保留优化器、课程阶段、种子序号和步数。未结算的对局换新种子重开。

~~~powershell
& $py -B -u -m spirelab.train --resume "$v5\latest.pt" --device cpu --threads 4 --target-steps 100000 --eval-every 50000 --save-every 25
~~~
