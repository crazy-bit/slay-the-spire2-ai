# 本地训练与远端展示

训练、模型推理、游戏进程和录像采集都在本地。浏览器访问远端只读看板，查看最近一次发布的统计和录像。远端没有训练接口，也不需要安装 Steam、PyTorch 或模型权重。

## 本地更新数据后

在 SpirePilotLab 根目录运行以下命令。确认本轮训练或实测已写完文件，等待录像控制器输出 `Saved`。

```powershell
.\.venv\Scripts\python.exe -B -m spirelab.publish
```

命令会在本机生成各版看板需要的 JSON 快照、复制网页、整理录像，再用 SSH 和 SCP 更新指定服务器。已上传且内容一致的视频会复用。输出 `Published` 后，刷新浏览器即可看到新数据。网页定期检查发布后的快照，不直接读取本地正在变化的训练文件。发布不提交 Git，也不上传权重、游戏文件、SSH 配置、原始训练轨迹或模型优化器状态。

连接参数从本机的 `publish.local.json` 读取。该文件被 Git 忽略。换机器时按以下结构填写，并在 OpenSSH 中为 host 配置用户、端口和密钥，预先核对主机指纹。

```json
{"host":"192.0.2.10","port":8796,"directory":"/srv/ai/slay-the-spire2-ai"}
```

目标为已经创建且父目录允许遍历的项目路径。服务器需要 Linux、Python 3.12、systemd，以及能安装服务的 SSH 账户。这里的端口用于 HTTP，SSH 端口由 OpenSSH 配置管理。服务仅绑定所指定的地址，不改变防火墙。所有能连接此地址的人都能浏览、下载录像。当前配置适合可信网络，未配置应用登录或 HTTPS。

- 首页 `/` 展示训练汇总。独立实验报告位于 `/v8`、`/v9`、`/v10`、`/v13`、`/v14`，录像库位于 `/videos`。
- 每次发布在 `releases/` 下生成独立版本，`current` 指向当前版本。视频按内容校验值存储在 `media/`，各版本使用硬链接。旧版本和上传包保留，定期检查磁盘空间。
- 服务 `spirepilot-dashboard.service` 使用 systemd 动态用户运行，开机启动。用 `systemctl status spirepilot-dashboard` 检查状态。需要回退时，将 `current` 指向已核对的历史版本，再执行 `systemctl restart spirepilot-dashboard`。

## 从 Git 恢复归档

仓库的 `archive/manifest.json` 为归档清单，每项依次是归档文件名、原始相对路径、字节数、SHA-256。数据包括各版训练权重与检查点、评估、样本、生成的地图状态、实测日志、录像和报告。游戏安装包、原版游戏资源、个人存档、本机配置、虚拟环境和临时编译目录不属于训练归档。仅浏览源代码时可以跳过 LFS 下载。

新克隆后，在仓库根目录执行以下命令。需要 Git LFS 和 Python 3.11 以上版本。

```powershell
git lfs install --local
git lfs pull
python restore_archive.py --verify
python restore_archive.py
```

恢复程序逐文件校验，不覆盖不同内容的文件。已有本地训练结果时，使用 `python restore_archive.py --dest 恢复副本` 解包到新的空目录。根目录恢复后可按 [实测说明](live/README.md) 配置本机游戏与运行环境。恢复历史快照不等于从零启动训练，做新实验时使用新的训练目录。
