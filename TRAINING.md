# SpirePilotLab V3 · 从零训练

V3 在 Windows 上用 V1/V2 的原版规则环境做在线强化学习。默认铁甲战士、进阶 0、完整对局，随机初始化权重，不读取 SpireNet、旧模型或玩家存档。本版本覆盖训练与离线评估。模组部署和自动进阶课程仍未实现。

## 本机继续训练

在工程根目录使用 PowerShell。已有训练目录 runs/iron-a0 时，下面的命令从最近完成的一轮再训练 10 轮。不要同时让两个进程写同一个训练目录。

```powershell
.\.venv\Scripts\python.exe -m spirelab.train --resume runs\iron-a0\latest.pt --device cpu --updates 10
```

## 从源码构建

Windows x64，已验证 Python 3.13 / .NET 9 / 游戏 v0.111.1。先按 README 编译运行器，再安装独立的训练依赖。CPU 环境使用以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements-v3.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

CUDA 为可选项，需在独立环境中安装与显卡和驱动匹配的 CUDA 版 PyTorch。--device auto 根据 torch.cuda.is_available() 选择设备，显存不足时改用 cpu 或降低 --minibatch。当前项目的硬件验证采用 CPU。

## 启动一组新实验

```powershell
.\.venv\Scripts\python.exe -m spirelab.train --run runs\experiment01 --character Ironclad --ascension 0 --seed 73 --envs 8 --horizon 64 --updates 20 --device cpu
.\.venv\Scripts\python.exe -m spirelab.evaluate runs\experiment01\initial.pt runs\experiment01\latest.pt --episodes 24 --workers 8
```

--run 必须指向新目录，省略时自动创建带时间戳的目录。--updates 始终代表本次新增的更新轮数。每轮默认采集 8 × 64 个决策，小游戏事件、选牌等都计入。训练期间额外预热 2 个新对局，进程峰值约为 envs + prefetch。可设 --prefetch 0 节约资源。--limit 是单局步数上限，默认 1800。--timeout 是单个请求的超时秒数。用 --help 查看全部参数。

## 模型和目标

- 共享的实体 Transformer 使用 3 层、4 个注意力头、96 维隐藏状态，默认 1,087,970 个参数。输入包括全局状态、候选动作、手牌、敌方意图、增益效果、牌组和可见的牌堆组成。类别 ID 使用固定散列桶，可能碰撞。牌堆按种类计数，模型看不到后续抽牌顺序。
- Actor 给动态候选动作逐项打分，屏蔽批次填充。Critic 从全局表示估计价值。V2 候选动作覆盖范围和 512 种组合选牌上限依然适用，未完整编码地图远端路线和全部角色机制。
- 训练按分布采样，评估取最大分数。PPO 使用 GAE、裁剪策略目标、价值损失、熵奖励、梯度裁剪和 KL 提前停止。默认 gamma 0.995、lambda 0.95、学习率 0.0003、小批次 64、每轮最多 3 遍数据。
- 默认回报为胜负 ±2、同幕前进 +0.08、进入下一幕 +0.45、生命变化除以 100。--sparse 可单独测试只在整局结算时给 ±1。回报为实验设计，不能替代通关率。
- 正常结算时下一状态的价值为 0。步数截断会用截断前最后一个观测的价值估计后续回报。运行器抛出 HostError 时丢弃该步、切断该槽位的优势递推并重开，异常不会计为战败。大量错误、初始化失败或非有限梯度会停止训练。

## 结果与恢复

| 文件 | 用途 |
|---|---|
| config.json | 环境指纹、模型和训练参数 |
| initial.pt | 随机初始化检查点 |
| latest.pt | 每次更新后原子替换，保留模型、优化器、计数、下一个种子和随机数状态 |
| update-XXXXXX.pt | 每隔 --save-every 轮留档，默认 10 轮 |
| metrics.jsonl | 每轮吞吐、损失、熵、KL、有效步数、完赛数、异常数 |
| episodes.jsonl | 各局种子、幕、层、胜负、累计奖励与截断状态 |
| errors.jsonl | 仅出现采样错误时生成 |
| evaluation.json | 每个模型在相同评估种子上的逐局结果，默认写到首个检查点所在目录 |

仅从 latest.pt 续训。加载时校验保存的运行器配置和特征版本，沿用原模型、策略超参数和角色。不会保存游戏进程内尚未完成的对局，恢复时会从下一批新种子开始，因此续训与连续运行的轨迹不完全相同。手动停止后可用最近的完整检查点继续。

评估种子带 V3EVAL 前缀，训练种子带 V3T 前缀。每轮比较使用同一批评估种子。mean_floor_in_act 为终局所在幕的层数，跨幕比较请同时看 act 和 floor。评估中发生异常或截断时返回非零退出码，并在报告中列出未完成局。频繁用这些种子调参后，需另留新种子做最终测试。
