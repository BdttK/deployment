# gk — Dual-Piper 真机推理部署

这是一个**独立**的真机推理部署目录，从 `/home/lee/challenge_ws/challenge_deploy`
中挑选并改造了可复用的推理链路，用于部署你自己微调的两个模型：

| 模型 | 推理协议 | 客户端入口 | 典型服务端 |
| --- | --- | --- | --- |
| OpenPI **pi0 / pi0.5**（微调后） | WebSocket + msgpack | `run_pi05_client.py` | openpi `scripts/serve_policy.py` |
| **FastWAM**（微调后） | HTTP JSON (`POST /infer`) | `run_fastwam_client.py` | 比赛环境 FastWAM `scripts/server.py` |
| **FastWAM 原生**（微调后） | WebSocket + msgpack，有状态逐帧 | `run_fastwam_native_client.py` | `BdttK/FastWAM` `scripts/fastwam_serve.py` |

> `challenge_ws` 只作为只读参考，本目录中的任何代码、配置、产物都不会写回它。
> 模型权重和推理服务运行在你自己的 GPU 服务器上；本目录只运行在机械臂控制端。
> FastWAM 的两种协议**互不兼容**：HTTP `:8765/infer` 与原生 msgpack WebSocket
> `:8001`，客户端会各自做协议预检，连错端口会直接报错。

---

## 1. 架构

```text
┌──────────────────────── 机器人端（本目录） ────────────────────────┐
│  RealSense ×3   ──┐                                              │
│  Piper ×2 (CAN) ──┼─> hardware/runtime.py                         │
│                    │      DualPiperObservationSource              │
│                    │            │ RobotSnapshot                    │
│                    │            v                                  │
│                    │      clients/openpi.py  |  clients/fastwam.py │
│                    │      clients/fastwam_native.py                 │
│                    │            │ payload                          │
│                    │            v                                  │
│                    │      websocket / HTTP  ───────────────┐       │
│                    │                                       │       │
│                    │      rollout/execution.py             │       │
│                    │      （chunk_sync / streaming）        │       │
│                    │            │ action chunk              │       │
│                    │            v                          │       │
│                    │      clients/base.py decode_action    │       │
│                    │            │ 关节 / 夹爪 / 末端位姿     │       │
│  Piper ×2 (CAN) <──┴────────────┘                          │       │
└────────────────────────────────────────────────────────────┼───────┘
                                                             │ 局域网
┌──────────────────────── GPU 服务器 ────────────────────────┼───────┐
│  pi0.5: openpi serve_policy.py  ws://0.0.0.0:<port>  <──────┘       │
│  FastWAM 原生: fastwam_serve.py  ws://0.0.0.0:8001                  │
│  FastWAM 比赛 HTTP: scripts/server.py  http://0.0.0.0:8765/infer    │
└─────────────────────────────────────────────────────────────────────┘
```

三种执行方式：

- `chunk_sync`：同步推理，拿到一个 chunk 后逐帧执行，再请求下一个。实现简单、行为确定。
- `streaming`：后台线程按 `--inference-rate` 持续推理，动作缓冲做时间维平滑
  （`latency_k` / `min_smooth_steps` / `buffer_max_chunks`）。延迟更低、动作更连续，
  是 `run_pi05_client.py` 的默认模式。
- **RTC（Real-Time Chunking）**：pi0.5 与原生 FastWAM 服务端均支持。RTC 把“推理期间
  客户端正在执行的动作”作为 prefix 对去噪做 inpainting/软引导，新 chunk 与旧 chunk 在
  边界处连续；服务端后台预取，客户端不再停顿等推理。pi0.5 客户端默认 `--rtc auto`
  （服务端 metadata 声明支持时启用），FastWAM 原生服务端默认 `--rtc`，可用 `--no-rtc`
  退回旧行为。
- FastWAM 原生协议客户端仍只有 `chunk_sync` 循环：新版服务端内部异步预取，每次
  `select_action` 立即返回，客户端逐帧串行调用即可。

---

## 2. 目录结构

```text
/home/lee/gk/
├── deployment/                 # 本目录：机器人控制端
│   ├── run_pi05_client.py          # pi0 / pi0.5 真机入口
│   ├── run_fastwam_client.py       # FastWAM 真机入口（比赛 HTTP /infer 协议）
│   ├── run_fastwam_native_client.py # FastWAM 真机入口（原生 msgpack WebSocket）
│   ├── hardware/                   # Piper SDK + RealSense 封装（与 challenge_deploy 一致）
│   │   ├── config.py               # YAML 配置加载
│   │   ├── constants.py            # 相机/CAN 默认值、14D 初始位姿、夹爪量纲
│   │   ├── conversions.py          # SDK 单位 <-> 弧度 / 米
│   │   ├── piper.py                # SinglePiperArm / DualPiperSystem
│   │   ├── realsense.py            # 三路 RGB 采集
│   │   ├── runtime.py              # 观测源（相机 + 机械臂 -> RobotSnapshot）
│   │   └── schemas.py              # 状态与快照数据结构
│   ├── clients/
│   │   ├── base.py                 # 动作解码、夹爪编码、指令下发
│   │   ├── openpi.py               # pi0/pi0.5 WebSocket 客户端（已去 openpi 依赖）
│   │   ├── fastwam.py              # FastWAM HTTP 客户端（比赛 /infer）
│   │   ├── fastwam_native.py       # FastWAM 原生 msgpack WebSocket 客户端
│   │   ├── slai_piper_policy.py    # state/action/image space 定义（与训练端对齐）
│   │   ├── specs.py                # spec 摘要
│   │   ├── websocket_client_policy.py
│   │   └── msgpack_numpy.py
│   ├── rollout/
│   │   ├── execution.py            # chunk_sync / streaming rollout 循环
│   │   ├── buffer.py               # 流式动作平滑缓冲
│   │   ├── recording.py            # 视频 / action / state 录制
│   │   ├── windowing.py            # 运行窗口、按 c 继续
│   │   ├── support.py              # 公共 CLI / 运行时辅助
│   │   └── metrics.py
│   ├── configs/
│   │   ├── dual_piper.yaml         # CAN、相机序列号、推理频率、平滑参数
│   │   └── policies/
│   │       └── pi05_piper.yaml     # pi0.5 的 state/action/image space、key、CHW
│   ├── scripts/
│   │   ├── probe_policy_server.py  # 不动机器人，直接探测 GPU 服务端
│   │   ├── mock_policy_server.py   # 本地 mock 服务端（协议自检）
│   │   └── selfcheck.sh            # 一键离线自检
│   ├── tests/                      # 33 项单元 + 协议端到端测试（无需真机/权重）
│   ├── docs/
│   │   ├── protocols.md            # 客户端-服务端精确报文格式
│   │   └── deployment.md           # 两模型服务端 + 机器人端部署步骤
│   ├── CLAUDE.md                   # 项目约定（challenge_ws 只读边界等）
│   ├── requirements.txt
│   └── pyproject.toml
├── openpi/                     # BdttK/openpi：服务器侧推理仓库（pi05_piper）
├── FastWAM/                    # BdttK/FastWAM：原生推理/训练仓库（fastwam_serve.py）
└── artifacts/                  # 录制产物（运行后生成）
```

---

## 3. 安装

机器人控制端建议使用与 `challenge_deploy/.venv` 相同版本组合（Python 3.10/3.11，
numpy 1.26、opencv 4.11、websockets ≥ 14）：

```bash
cd /home/lee/gk/deployment
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

说明：

- `piper_sdk`、`pyrealsense2` 只有机械臂控制端需要；GPU 服务器端不需要本目录。
- 客户端**不需要**安装 `openpi`、`torch`、`lerobot`。pi0.5 的输入/输出空间由
  `configs/policies/pi05_piper.yaml` 描述。
- 如果控制端已安装 `openpi` 包，也可以不用 YAML，直接传
  `--train-config <你的训练配置名>`，此时与 challenge_deploy 的行为完全一致。

---

## 4. 硬件配置

编辑 `configs/dual_piper.yaml`：

```yaml
robot:
  left:  {can_name: can0}
  right: {can_name: can1}
cameras:
  enabled: true
  width: 640
  height: 480
  fps: 30
  serials:
    cam_high: "339222071893"        # 本机 platform_2 已核对的映射
    cam_right_wrist: "419522070862"
    cam_left_wrist: "419622072371"
policy:
  inference_rate: 3.0               # streaming 模式下的推理请求频率
  latency_k: 8
  min_smooth_steps: 8
  buffer_max_chunks: 10
```

- 查看相机序列号：`python -c "from hardware.realsense import list_realsense_devices; print(list_realsense_devices())"`
- CAN 接口需提前 `sudo ip link set can0 up type can bitrate 1000000`（左右臂分别 up）。
- 默认初始位姿在 `hardware/constants.py:DUAL_PIPER_INIT_JOINTS`，可用 `--init-joints` 覆盖。
- 命令行可临时覆盖：`--left-can`、`--right-can`、`--camera-high-serial` 等。

---

## 5. 先自检，再上电

### 5.1 单元 + 协议测试（无需真机/权重）

```bash
cd /home/lee/gk/deployment
PYTHONPATH=. python -m unittest discover -s tests -v
```

应看到 `Ran 33 tests ... OK`。

### 5.2 本地 mock 链路

终端 A（模拟服务端，三选一）：

```bash
python scripts/mock_policy_server.py --kind both            # pi0.5 + FastWAM HTTP
python scripts/mock_policy_server.py --kind fastwam-native  # FastWAM 原生 WebSocket :8001
```

终端 B（模拟客户端探测，不会连接机械臂）：

```bash
python scripts/probe_policy_server.py --kind pi05   --infer --prompt "test"
python scripts/probe_policy_server.py --kind fastwam --infer --prompt "test"
python scripts/probe_policy_server.py --kind fastwam-native --infer --instruction "test"
```

pi0.5 / FastWAM HTTP 返回 `infer_ok: true` 且 action shape 为 `[N, 14]`；
FastWAM 原生返回 `[1, 14]`（服务端每次只回一步 32D，客户端抽成 14D）。
三条都通过说明报文、序列化、动作解码正常。

### 5.3 探测你的 GPU 服务器

```bash
# pi0.5：只读 metadata
python scripts/probe_policy_server.py --kind pi05 --host <server-ip> --port 8001

# pi0.5：真发一帧零观测；能返回 [horizon, 14] 就说明可以上真机
python scripts/probe_policy_server.py --kind pi05 --host <server-ip> --port 8001 \
    --infer --policy-config configs/policies/pi05_piper.yaml --prompt "fold the cloth"

# FastWAM：空 payload 预检（应返回 HTTP 400 且提到 images）
python scripts/probe_policy_server.py --kind fastwam --host <server-ip> --port 8765

# FastWAM：真发一帧零观测
python scripts/probe_policy_server.py --kind fastwam --host <server-ip> --port 8765 \
    --infer --prompt "grasp the towel to clean the plate"

# FastWAM 原生（fastwam_serve.py）：reset 握手 + 真发一帧零观测，返回 [1, 14]
python scripts/probe_policy_server.py --kind fastwam-native --host <server-ip> --port 8001 \
    --infer --instruction "Pick up the pen, hand it over to the other arm and then place it in to the pen holder"
```

> `fastwam-native` 的 `--instruction` 是训练指令文本（服务端包成
> `DEFAULT_PROMPT.format(task=...)`）；服务端 Hydra 的 `--task cobotmagic` 是另一个
> 参数，只影响配置，不在报文里。

### 5.4 本机已完成的验证（2026-11-23）

- `deployment/.venv` 已按 `requirements.txt` 建好（Python 3.10）。
- 23 项测试全部通过（2026-11-24 新增 FastWAM 原生客户端后为 33 项）。
- 2026-11-24：新增原生 WebSocket 客户端 `run_fastwam_native_client.py` +
  `clients/fastwam_native.py`，与 `scripts/mock_policy_server.py --kind fastwam-native`
  完成 reset/select_action 端到端验证（含“连到 openpi 服务端时报协议错误”的用例）。
  真机 dry-run 需等你那台 GPU 服务器启动 `fastwam_serve.py` 后再跑。
- 使用本机 3 路 RealSense（`339222071893 / 419622072371 / 419522070862`）和
  can0/can1 **只读**状态，对本地 mock 服务分别跑了两个真实入口的 `--dry-run --record`：
  - `run_pi05_client.py`：拿到 32D 真实状态，送 CHW 三视角图，解码 14D 动作，
    生成视频与 npz，产物在 `artifacts/dryrun_records/`。
  - `run_fastwam_client.py`：HTTP 预检 + 推理 + 录制同样通过。
- 真实 GPU 服务器 `10.30.40.5` 在当前网络不可直连；已通过 SSH 隧道
  `js4.blockelite.cn:10500` 映射到本机 **8001** 验证成功。
- 真实 `pi05_piper` 服务返回 `[50, 14]` 动作；用真实相机 + 真实 32D 状态跑
  `run_pi05_client.py --dry-run --record` 通过，产物在 `artifacts/real_pi05_dryrun/`。
- 注意：服务端实际监听 **8001**（若你按旧文档用 8000，客户端改 `--port` 即可）。
- 首次真机短程（streaming，8 步，10 Hz）：控制周期 0.1003 s，action/state 跟随误差
  均值 0.005 rad、最大 0.037 rad，无推理错误。
- 实测单次推理 **1.15–1.55 s**。`chunk_size=8` 只覆盖 0.8 s，10 Hz 下会供不上；
  长程运行建议 `--chunk-size 16`（覆盖 1.6 s）或把 `--fps` 降到 6–7。
  用 `rollout_metrics.json` 里的 `empty_action_polls` 判断是否仍供不上。
- 对当前位姿做 50 步 chunk 分析（不动机器人）：前 ~20 步关节位移很小，之后右臂
  明显加速（50 步内 shoulder ≈ +1.2 rad）。因此每次只执行 8 步就重规划，可能一直
  截断在慢启动段；长程验证建议 `--chunk-size 20`。

---

## 6. 部署 pi0.5

### 6.1 GPU 服务器端（openpi）

服务器侧仓库是 `BdttK/openpi`（含 `pi05_piper` 配置）；本机参考副本在
`/home/lee/gk/openpi`，GPU 服务器上按你自己的路径执行（已验证路径为
`/root/gk/openpi`）。首次：

```bash
cd /root/gk/openpi
uv sync
```

启动策略服务（注意 `--port` 必须写在 `policy:checkpoint` **前面**）：

```bash
cd /root/gk/openpi
CUDA_VISIBLE_DEVICES=2 uv run --no-dev scripts/serve_policy.py \
    --port 8001 \
    policy:checkpoint \
    --policy.config=pi05_piper \
    --policy.dir=/root/gk/openpi/checkpoints/pi05_cobotmagic/400
```

- ckpt 目录需包含 `params/` 和
  `assets/RoboSynChallenge/cobotmagic_Real_items_handover_train/norm_stats.json`。
- 健康检查：`curl http://<server-ip>:8001/healthz` 返回 `OK`。
- 防火墙放行对应端口；控制端 `nc -vz <server-ip> 8001`。
- 当前已验证的服务端实际监听 **8001**；你要是启动在 8000，客户端 `--port` 跟着改即可。

`pi05_piper` 的实际输入约定（见 `src/openpi/policies/piper_policy.py`）：

- 客户端发 **32D** state；`PiperInputs` 取 `[0:6, 6, 16:22, 22]` 成 14D，ee 位姿被丢弃；
- 请求键是 **`state` / `images` / `prompt`**（repack 之后），不是 `observation.*`；
- 图像是 **CHW** uint8（本目录 `pi05_piper.yaml` 已设 `image_layout: chw`）；
- 模型输出 32D，`PiperOutputs` 截成 **14D** joint+gripper；
- 已验证的实机节奏：**10 Hz 控制，每次执行 chunk 的前 8 步**（spec 里 `default_chunk_size: 8`）。

> **`serve_policy.py` 不需要为客户端修改。** 它只负责加载 `pi05_piper` 配置与 ckpt，
> 真正的输入/输出契约由训练配置的 transform（`PiperInputs` / `PiperOutputs`）决定。
> 用比赛数据训练不等于要套用比赛 `challenge_deploy` 客户端的接口：同一个数据集在
> `pi05_piper` 里被预处理成“32D state + CHW 图像 + 14D action”。
> 为了迎合旧客户端而改服务端（例如加 HWC 转换）会偏离训练时的预处理，反而损害效果。
> 因此匹配工作只发生在机器人端（本目录已按 `pi05_piper` 对齐）。

### 6.2 机器人端

先只验证配置和 payload，不连服务器、不动机器人：

```bash
python run_pi05_client.py --spec-only
```

再 dry-run（连服务器、读相机和机械臂状态、推理一次，但不下发动作）：

```bash
python run_pi05_client.py \
    --host <server-ip> --port 8001 \
    --policy-config configs/policies/pi05_piper.yaml \
    --prompt "pick up the pen and place it in the holder" \
    --control-mode joints --dry-run
```

正式运行建议：

```bash
python run_pi05_client.py \
    --host <server-ip> --port 8001 \
    --policy-config configs/policies/pi05_piper.yaml \
    --prompt "pick up the pen and place it in the holder" \
    --control-mode joints \
    --execution-mode streaming --fps 10 \
    --rollout-steps 600 --record
```

> `pi05_piper` 训练/实机节奏是 10 Hz；`--fps 30` 只适用于按 30 Hz 训练的策略。

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--control-mode joints` / `ee_pose` | 关节空间或末端位姿控制；需与训练 action space 匹配 |
| `--execution-mode chunk_sync` / `streaming` | 阻塞式 / 异步平滑 |
| `--state-gripper policy\|meters\|old` | 送入 policy 的夹爪表示，默认 `policy`（0-1 归一化） |
| `--action-gripper policy\|meters\|binary\|old` | policy 输出的夹爪解释方式，默认 `policy` |
| `--chunk-size` | 每个 chunk 执行多少帧，默认取 spec 的 `default_chunk_size`（pi05_piper 为 8） |
| `--dry-run` | 只推理、打印解码后的首个动作，不驱动机械臂 |
| `--window` | 每步显示执行窗口；按 `c`+回车继续 |
| `--record` | 录制三视角 + action/state 曲线视频及 npz |

---

## 7. 部署 FastWAM

> ⚠️ **两个互不兼容的协议**：
> - **比赛 HTTP 服务**（§7.1）：`POST /infer`，端口 8765，一次返回 14D action chunk。
> - **原生 WebSocket 服务**（§7.2）：`BdttK/FastWAM` 的 `scripts/fastwam_serve.py`，
>   msgpack、默认 8001、有 reset/select_action 会话语义，每次回一步 32D action。
>
> 客户端入口分别是 `run_fastwam_client.py` 和 `run_fastwam_native_client.py`；
> 连错服务端会在预检/握手阶段直接报协议错误，不会下发错误动作。

### 7.1 比赛 HTTP 服务（`POST /infer`）

#### 7.1.1 GPU 服务器端

```bash
cd <fastwam_repo>
python scripts/server.py \
    --checkpoint <ckpt>/checkpoints/weights/step_xxx.pt \
    --port 8765
```

客户端发送：三路当前帧 RGB（base64 PNG）、32D raw proprio、`instruction`、
`action_horizon`，期望返回 14D（双臂 6 关节 + 1 夹爪）action chunk。

#### 7.1.2 机器人端

```bash
python run_fastwam_client.py \
    --host <server-ip> --port 8765 \
    --prompt "grasp the towel to clean the plate" \
    --execution-mode streaming --fps 30 \
    --rollout-steps 600 --record
```

- 默认 `--state-gripper policy --action-gripper policy`，即训练侧 0-1 夹爪开度，
  硬件层自动与米制开口互转。
- `--action-horizon` 默认 32；`--num-inference-steps` / `--seed` 可透传给服务端。
- `--skip-server-preflight` 跳过空 payload 预检（服务端协议不匹配时不要加）。
- FastWAM 服务端默认不返回预测视频；只有 `--save-video-pred` 启动时才可能在录制结束时拉取。

### 7.2 原生 WebSocket 服务（`BdttK/FastWAM` `fastwam_serve.py`）

参考副本在 `/home/lee/gk/FastWAM`；真机操作细节见其
`docs/cobotmagic_fastwam_inference.md`。

#### 7.2.1 GPU 服务器端

一次性准备（权重、Wan 组件、ActionDiT backbone）见 FastWAM 仓库文档；之后：

```bash
cd /root/gk/FastWAM
conda activate fastwam
python scripts/fastwam_serve.py \
    --ckpt checkpoints/fastwam_cobotmagic_20261120/model.pt \
    --stats checkpoints/fastwam_cobotmagic_20261120/dataset_stats.json \
    --task cobotmagic \
    --device cuda:0 \
    --host 0.0.0.0 --port 8001 \
    --num-inference-steps 10 \
    --replan-steps 8
```

- `--task cobotmagic` 是服务端 Hydra 配置名，不是指令文本；**不要**把它当成客户端的
  `--instruction`。
- chunk 长度、去噪步数、重规划间隔都在服务端命令行，客户端不发送。
- 看到 `serving native FastWAM on 0.0.0.0:8001` 即就绪；端口要和 openpi 错开。

#### 7.2.2 机器人端

```bash
# 1) 只看 spec，不连服务/硬件
python run_fastwam_native_client.py --spec-only

# 2) 只探服务端（reset 握手 + 一帧零观测），不动机器人
python scripts/probe_policy_server.py --kind fastwam-native --host 127.0.0.1 --port 8001 \
    --infer --instruction "<训练指令原文>"

# 3) 连硬件但不下发动作
python run_fastwam_native_client.py --host 127.0.0.1 --port 8001 \
    --instruction "<训练指令原文>" --dry-run

# 4) 正式运行（10 Hz，与数据集一致）
python run_fastwam_native_client.py --host 127.0.0.1 --port 8001 \
    --instruction "<训练指令原文>" \
    --fps 10 --rollout-steps 600 --record
```

默认指令是 CobotMagic items-handover 的原文
`Pick up the pen, hand it over to the other arm and then place it in to the pen holder`；
训练用的是什么就必须发什么。`--dry-run` 会额外打印 14D 动作和当前关节，方便先核对
“绝对 vs 增量”和 FK/rot6d 约定。

> 带宽：原生协议每步发 3 路原始 640×480 RGB（约 2.7 MB），10 Hz 约 27 MB/s。
> 直连局域网没问题；走 SSH 隧道/公网时先确认带宽，必要时在服务端侧降采样前
> 通过客户端改相机分辨率（`configs/dual_piper.yaml`），不要两侧各缩一次。

#### 7.2.3 和 HTTP 版的差异

| 项 | 比赛 HTTP（§7.1） | 原生 WebSocket（§7.2） |
| --- | --- | --- |
| 端口/入口 | `:8765/infer`，`run_fastwam_client.py` | `:8001`，`run_fastwam_native_client.py` |
| 预检 | POST 空对象，期望 400 含 `images` | `{"type":"reset"}`，期望 `{"ok":true}` |
| 指令字段 | `instruction` | `task`（`--instruction`/`--prompt`） |
| 响应 | `[horizon, 14]` chunk | 每步 `32D`，客户端抽 14D |
| 执行模式 | `chunk_sync` / `streaming` | 只能 `chunk_sync`（服务端有状态，必须串行） |
| 服务端旋钮 | 客户端可透传 `action_horizon` 等 | 全在服务端 CLI（`--replan-steps` 等） |
| 预测视频 | 可选 `predicted_video_b64` | 无；服务端 `--visualize-future` 落盘 |

### 7.3 原生服务端的节奏

- 控制频率 10 Hz；服务端每 `--replan-steps` 次 `select_action` 跑一次 chunk 推理，
  其余调用直接回队列。推理一次性 1–2 s 会落在 chunk 边界那一帧，属于正常抖动。
- 若机器人等动作（chunk 太短/推理太慢），增大服务端 `--replan-steps` 或降低
  `--num-inference-steps`；客户端 `--fps` 只决定下发节奏。
- 被 Ctrl-C / 中断后，客户端会自动发 `reset` 清空服务端残留动作。

---

## 8. 产物

`--record` 会在 `artifacts/pi05_records/<stem>/`、`artifacts/fastwam_records/<stem>/`
或 `artifacts/fastwam_native_records/<stem>/` 生成：

- `<stem>_videos.mp4`：三视角 + action/state 曲线
- `<stem>_action_states.npz`：`actions`、`states`、`timestamps_s`、`action_names`、`state_names`
- `<stem>_frame1.png`：首帧
- `<stem>_rollout_metrics.json`：推理/下发耗时统计
- `--save-sep`：额外每路相机单独视频

---

## 9. 排障

| 现象 | 排查 |
| --- | --- |
| 连接 openpi 一直等待 | `nc -vz <ip> 8001`；服务端是否 `0.0.0.0`；是否被防火墙拦截 |
| `Action dim ... smaller than expected` | 服务端 action 维度与 `action_space` 不一致；改 `configs/policies/pi05_piper.yaml` |
| 服务端报 `KeyError: 'state'` | openpi 期望 repack 后的 `state/images/prompt`；确认 spec 里 `payload_format: repacked` |
| 服务端报 state 维度/键错误 | `state_space` / `image_layout` 与训练配置不一致；用 `--spec-only` 核对 |
| FastWAM 预检失败 | 端口/路径不对，或服务端不是 FastWAM `/infer` 协议 |
| `Native FastWAM handshake ... failed` | 端口上是 openpi 或 HTTP 服务，不是 `fastwam_serve.py`；核对端口/隧道 |
| `Native FastWAM 'action' must be 32D` | 回 14D 说明连到了 HTTP `/infer`；回 2D chunk 说明连到了 openpi |
| Native 推理超时 | 增大 `--request-timeout`；看服务端显存/队列；首次 chunk 推理最慢 |
| Native 连接被 1011 关闭 | 服务端 `fastwam_serve.py` 处理器抛异常：看**服务器终端 traceback**。`KeyError: 'images'` = 服务器是旧版（< 92277d1，协议用 `input_image`），`git pull` 后重启；CUDA OOM = 显存不足/被占；否则核对 ckpt/stats/task。客户端会保存录制和 metrics 后以退出码 1 结束 |
| 想在不动机器人的情况下复现 1011 | `probe_policy_server.py --kind fastwam-native --infer --instruction "..."`（零观测，一步推理） |
| 夹爪方向相反/不动 | 检查 `--state-gripper` / `--action-gripper`，必要时 `--gripper-effort`、`--gripper_threshold` |
| 动作抖动 | pi0.5：默认 `streaming` + `--rtc auto`；非 RTC 路径调大 `--min-smooth-steps`、调小 `--latency-k` |
| 推理等待导致动作停顿 | 实测单次推理 1.15–1.55 s；把 `--chunk-size` 提到 16（覆盖 1.6 s）或降低 `--fps`；看 metrics 的 `empty_action_polls` |
| 超时 | 提高 `--request-timeout`（FastWAM）或检查服务端显存/排队 |

安全：首次上真机务必先 `--dry-run`，并保持急停可达。`Ctrl-C` 会停止下发并保存录制；
机械臂保持最后指令位置。

---

## 10. 与 challenge_deploy 的差异

已移除与本任务无关或不适合独立部署的部分：

- finals 现场站控（`run_finals_*`、`finals_*`、`setup_finals` 等）
- LeRobot/数据集资产、train-distribution 首帧生成（`rollout/assets.py`、`lerobot_assets.py`）
- X-VLA / Motus / DreamZero / OpenPI-Sim / HDF5 teleop
- `clients/openpi.py` 对 `openpi` 包的强制依赖（改为 YAML policy spec，仍保留 `--train-config` 兼容）
- `clients/slai_piper_policy.py` 对 `torch` 的顶层依赖（改为惰性导入，部署端不再需要 torch）

保留并验证的部分：Piper/RealSense 硬件层、动作解码与夹爪编码、chunk/streaming rollout、
录制、指标、全部公共 CLI 行为。
