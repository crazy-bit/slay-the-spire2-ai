# SpirePilotLab · V14

[V14 独立测试与搜索开销](V14.md) · [本机 V14 看板](http://127.0.0.1:8796/v14)

铁甲战士 A0 在 1,000 个新种子上直打通关 22 局，离线搜索通关 353 局。搜索最多尝试 12 条路线，允许战斗重试。只保留前两条路线时通关 114 局。训练权重、逐局日志和实测录像使用 Git LFS 归档，游戏程序和本机配置不随仓库分发。

[实战控制与录像](live/README.md) · [恢复训练数据与发布只读看板](PUBLISH.md)

[V11–V13 策略迭代与评估](V13.md) · [本机 V13 看板](http://127.0.0.1:8795/v13)

[V10 首领专用策略、卡组规划与同种子对照](BOSSES.md) · [本机 V10 看板](http://127.0.0.1:8794/v10)

[V9 搜索蒸馏、首领 PPO 与四组独立测试](DISTILLATION.md) · [本机 V9 看板](http://127.0.0.1:8793/v9)

[V8 示范采集、卡组估值、融合搜索与复现](FUSION.md) · [本机 V8 测试与回放](http://127.0.0.1:8792/v8)

[V7 第三幕训练、前瞻搜索和独立测试](ENDGAME.md) · [本机 V7 看板](http://127.0.0.1:8791/?run=iron-a0-v7)

[V6 第二幕专项与存档校验](PRACTICE.md) · [本机 V6 看板](http://127.0.0.1:8791/?run=iron-a0-v6)

[V5 分层策略、训练与决策回放](HIERARCHY.md) · [本机 V5 看板](http://127.0.0.1:8791/?run=iron-a0-v5)

[V4 课程学习实验与复现步骤](CURRICULUM.md) · [本机 V4 看板](http://127.0.0.1:8791/?run=iron-a0-v4)

本机 Windows 单人强化学习环境。V1 让 Python 通过 JSON 管道驱动游戏规则。V2 为每个活跃对局分配独立的 .NET 进程，提供批量操作和并行基准测试。无需游戏窗口、桌面操作、显卡、SpireNet 权重或 AIAdvisor。V3 使用随机初始化的 Transformer 和 PPO 做在线强化学习。训练和固定种子评估见 [V3 训练指南](TRAINING.md)。

[实时训练看板、暂停和续训说明](MONITOR.md)

## 快速开始

在 PowerShell 中解压源码包并进入工程根目录，或使用下方 Git 命令获取远程版本。把 --game 参数改为本机的游戏安装目录。首次构建完成后，可以直接运行示例和测试。

```powershell
git clone https://github.com/crazy-bit/slay-the-spire2-ai.git
Set-Location slay-the-spire2-ai
python setup_lab.py --game 'C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2'
python demo.py --route --seed route1 --lang zh
python -m unittest discover -s tests -v
python -m spirelab.bench --workers 1 4 8 --episodes 8 --output reports/quick.json
```

示例会覆盖 reports/episode.jsonl。需要保留旧轨迹时，用 --output 指定新文件。默认测试策略按顺序出牌，优先休息。--route 是用于测试跨幕切换的简易规则策略。两者都只读取观测，不使用训练权重。每个决策点计为一步，地图、事件和选牌也计入。

## 环境要求与重新构建

依赖 Windows x64、Python 3.11+、.NET 9 SDK 和正版游戏。运行 V1/V2 无需 pip 安装，V3 另需 PyTorch 和 NumPy。已测游戏 v0.111.1，commit cc1f9462。游戏更新后先关闭本工程启动的环境，重新构建并重跑测试。不同版本的游戏 API 可能需要适配。

```powershell
python setup_lab.py --game 'C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2'
```

构建脚本从本机安装目录引用 sts2.dll 和依赖，从本地 PCK 读取中英文文本，在工程内部生成运行缓存与 local.json。它不写入 Steam 安装目录。请勿将本地游戏资源、缓存和 DLL 随项目分发。运行器采用游戏内置测试模式与独立进程，禁用原运行器的读写存档、设置玩家和调试房间命令。不会继续 Steam 中的真实对局。每次 reset 都启动全新的进程，避免静态对象和随机数在对局间串扰，代价是启动开销。

## V1 单环境

```python
from spirelab import Env, baseline

with Env(character="Ironclad", ascension=0, lang="zh") as env:
    state = env.reset(seed="run_1")
    level_map = env.map()
    while True:
        i = baseline(state, env.actions)  # 换成自己的策略，返回当前列表下标
        state, reward, terminated, truncated, info = env.step(i)
        if terminated or truncated:
            print(state["context"], reward, info["steps"])
            break
```

- 可选角色为 Ironclad、Silent、Defect、Regent 和 Necrobinder。进阶 0 到 10。语言 en 或 zh。
- reset 返回原始字典。step 返回五元组。接口没有依赖 Gymnasium，也没有固定长度的观测空间。env.actions 随每步更新，下标只对当前状态有效。批量训练时可将各环境候选列表填充到本批次最大长度，并屏蔽填充项。
- state["decision"] 包括 event_choice、map_select、combat_play、card_reward、card_select、bundle_select、rest_site、shop 和 game_over。state["context"] 包含当前幕和幕内楼层。战斗还提供手牌、能量、敌人意图、药水、遗物以及抽牌堆、弃牌堆和消耗堆的有序多重集。抽牌堆按 ID 排序，隐藏未来抽牌顺序。
- 默认奖励为胜 +1，败 −1，其他 0。max_steps 默认为 3000，达到步数上限会截断且不记为战败。每条请求默认等待 20 秒。失败、超时或没有受支持的候选动作会抛出 HostError，不能作为负样本。reset 可恢复单个环境。批量请求遇到进程错误时整个批次关闭，需重新创建 VectorEnv。
- env.actions 是筛选后的候选列表，最终以原版引擎判定为准。组合选牌最多列出 512 种组合。药水主要支持战斗中主动使用，未穷举主动丢弃、战斗外使用以及所有特殊交互。部分奖励和宝箱由运行器自动处理。游戏逻辑使用原版程序集，界面和动画等待由无渲染适配器代替，特殊事件和模组内容不保证与图形客户端完全一致。

## V2 多进程

```python
from spirelab import VectorEnv, baseline

with VectorEnv(4) as batch:
    states = batch.reset(["lab1", "lab2", "lab3", "lab4"])
    serial = 4
    for _ in range(200):
        indices = [baseline(env.state, env.actions) for env in batch.envs]
        results = batch.step(indices)
        restart = {}
        for slot, (obs, reward, done, limit, info) in enumerate(results):
            if done or limit:
                serial += 1
                restart[slot] = f"lab{serial}"
        if restart:
            batch.reset_at(restart)
```

step 接收按槽位排列的动作下标，None 表示本轮暂停该槽位。reset_at 只重开指定槽位。批量返回保持槽位顺序。Python 用线程并发读写管道，真正执行规则的是独立的 .NET 进程。基准测试按空闲槽位动态分配下一局，避免等待最慢的对局。同步批量训练的实际吞吐量可能更低。

## 复测性能

```powershell
python -m spirelab.bench --workers 1 4 8 16 --episodes 40 --character all --output reports/recheck.json
```

每组复用同一批种子和角色。默认 A0。报告逐局保存进程号、决策次数、结算、耗时及状态与动作序列的 SHA-256 摘要。unmatched_indices 是相对首组不一致的零基下标。若存在未完成局或轨迹差异，命令返回非零退出码。吞吐量按实际结算局决策数除以整组墙钟时间计算，包含进程启动、轨迹摘要和回收。step 延迟只统计一次 Python 到 .NET 再返回的调用。没有 GPU 推理、反向传播或训练更新。

## 代码来源

无渲染层基于 [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli/tree/fec723a21741a1a33a4f54dc9b28c50df31d6e45)，MIT 许可和本地变更见 engine/LICENSE、engine/UPSTREAM.md。Python 环境、批量接口、基准、决策样例和测试在本项目内独立实现。
