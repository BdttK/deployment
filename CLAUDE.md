# gk 项目约定（务必遵守）

## 只读边界

- `/home/lee/challenge_ws/`（含 `challenge_deploy/`）是**比赛测评环境，严格只读**。
  任何时刻都不得创建、修改、删除其中的任何文件，也不得在其中运行会写缓存的命令
  （例如直接用它自带的 `.venv/bin/python` 而不设 `PYTHONDONTWRITEBYTECODE=1`，
  或在其中执行 `git status` 刷新索引）。
- 所有代码、配置、测试、产物只能写在 `/home/lee/gk/` 下。
- 需要借鉴 `challenge_deploy` 的代码时，先阅读，再复制到 `gk` 后修改。

## 项目目标

在 `/home/lee/gk/deployment/` 中维护一套独立的双 Piper 真机推理部署；
`/home/lee/gk/openpi/`（`BdttK/openpi`）是服务器侧推理仓库，作为协议/配置参考，
不要在未确认时改动它。

- 微调后的 **OpenPI pi0 / pi0.5**：WebSocket + msgpack，入口 `run_pi05_client.py`；
  输入/输出空间由 `configs/policies/pi05_piper.yaml` 描述，部署端**不要**依赖
  `openpi` / `torch` / `lerobot`。
  已按 `BdttK/openpi` 的 `pi05_piper` 对齐：32D state、CHW 图像、14D 动作、
  默认执行 chunk 前 8 步、10 Hz；服务端命令见 `docs/deployment.md`。
- **FastWAM** 有两个**互不兼容**的客户端，不要混用协议：
  - `run_fastwam_client.py` / `clients/fastwam.py`：比赛环境 HTTP `POST /infer`
    （32D proprio、14D action chunk、默认 :8765）。
  - `run_fastwam_native_client.py` / `clients/fastwam_native.py`：`BdttK/FastWAM`
    原生 `fastwam_serve.py`（msgpack WebSocket、默认 :8001、有状态逐帧
    reset/select_action、每次回一步 32D，客户端抽 14D 关节+夹爪）。
  - 两者都在连硬件前做协议预检，连错服务端直接报错。
- 模型权重与推理服务在用户自己的 GPU 服务器上，通过 `--host/--port` 连接。
  机器人控制端只运行本目录代码。

## 开发约定

- 改动后运行：`PYTHONPATH=. python -m unittest discover -s tests -v`（当前 33 项）。
- 无真机/权重时，用 `scripts/mock_policy_server.py` + `scripts/probe_policy_server.py` 验证链路。
- 协议细节以 `docs/protocols.md` 为准；服务端/客户端维度不一致时先改 policy spec，不要改硬件层量纲。
- 部署端 Python 依赖见 `requirements.txt`；`piper_sdk`/`pyrealsense2` 只有机器人控制端需要。
