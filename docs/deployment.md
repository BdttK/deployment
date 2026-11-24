# 部署 Runbook

本文是首次上线与日常使用的检查清单。协议细节见 [protocols.md](protocols.md)，
完整参数说明见 `README.md`。

---

## 0. 网络

GPU 服务器：

```bash
# 服务端必须监听 0.0.0.0，而不是 127.0.0.1
ss -lntp | grep -E '8001|8765'
# 云服务器/防火墙放行端口
sudo ufw allow 8001/tcp    # pi0.5
sudo ufw allow 8765/tcp    # FastWAM
```

机器人控制端：

```bash
nc -vz <server-ip> 8001
nc -vz <server-ip> 8765
```

若不在同一局域网，优先使用 VPN / 专线；临时可用 SSH 隧道：

```bash
ssh -N -L 8001:127.0.0.1:8001 user@<server-ip>
ssh -N -L 8765:127.0.0.1:8765 user@<server-ip>
# 然后客户端 --host 127.0.0.1
```

注意：SSH 隧道会增加往返延迟，`streaming` 模式的 `--inference-rate` 需要相应调低。

---

## 1. 机器人端一次性准备

```bash
cd /home/lee/gk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# CAN
sudo ip link set can0 up type can bitrate 1000000
sudo ip link set can1 up type can bitrate 1000000

# 相机序列号
python -c "from hardware.realsense import list_realsense_devices; print(list_realsense_devices())"
# 填入 configs/dual_piper.yaml 的 cameras.serials

# 离线自检（不接硬件）
PYTHONPATH=. python -m unittest discover -s tests -v
```

---

## 2. pi0.5 上线

### 服务器

```bash
cd /root/gk/openpi          # 本机参考副本：/home/lee/gk/openpi
CUDA_VISIBLE_DEVICES=2 uv run --no-dev scripts/serve_policy.py \
    --port 8001 \
    policy:checkpoint \
    --policy.config=pi05_piper \
    --policy.dir=/root/gk/openpi/checkpoints/pi05_cobotmagic/400

curl http://127.0.0.1:8001/healthz
```

确认：ckpt 内含 `params/` 与该 run 的 `norm_stats.json`；客户端 spec 与
`piper_policy.py` 一致（32D state、CHW 图像、14D 动作、默认执行 8 步）。

### 控制端

```bash
# 1) 只看 spec，不连服务
python run_pi05_client.py --spec-only

# 2) 只探服务端，不动机器人
python scripts/probe_policy_server.py --kind pi05 --host <ip> --port 8001 \
    --infer --policy-config configs/policies/pi05_piper.yaml --prompt "<任务指令>"

# 3) 连硬件但不下发动作
python run_pi05_client.py --host <ip> --port 8001 \
    --prompt "<任务指令>" --control-mode joints --dry-run

# 4) 正式运行（建议先 100~200 步）
python run_pi05_client.py --host <ip> --port 8001 \
    --prompt "<任务指令>" --control-mode joints \
    --execution-mode streaming --fps 30 \
    --rollout-steps 200 --record
```

检查 `--dry-run` 输出的 `first_action` 是否在合理范围（关节 rad、夹爪 0–1）。

---

## 3. FastWAM 上线

FastWAM 有两个互不兼容的服务端协议，先确认服务器上跑的是哪个：

| 服务端 | 协议 | 端口 | 客户端 |
| --- | --- | --- | --- |
| 比赛环境 `scripts/server.py` | HTTP `POST /infer` | 8765 | `run_fastwam_client.py` |
| `BdttK/FastWAM` `scripts/fastwam_serve.py` | msgpack WebSocket，有状态 | 8001 | `run_fastwam_native_client.py` |

> 注意 openpi 常用 8001，和原生 FastWAM 默认端口冲突；两个服务不要抢同一端口。
> 客户端连错协议会在预检/握手阶段直接报错。

### 3.1 比赛 HTTP 服务（`POST /infer`）

#### 服务器

```bash
cd <fastwam_repo>
python scripts/server.py \
    --checkpoint <ckpt>/checkpoints/weights/step_xxx.pt \
    --port 8765
```

#### 控制端

```bash
# 1) 空 payload 预检
python scripts/probe_policy_server.py --kind fastwam --host <ip> --port 8765

# 2) 真发零观测
python scripts/probe_policy_server.py --kind fastwam --host <ip> --port 8765 \
    --infer --prompt "<任务指令>"

# 3) dry-run
python run_fastwam_client.py --host <ip> --port 8765 \
    --prompt "<任务指令>" --dry-run

# 4) 正式运行
python run_fastwam_client.py --host <ip> --port 8765 \
    --prompt "<任务指令>" \
    --execution-mode streaming --fps 30 \
    --rollout-steps 200 --record
```

### 3.2 原生 WebSocket 服务（`fastwam_serve.py`）

#### 服务器

```bash
cd /root/gk/FastWAM          # 本机参考副本：/home/lee/gk/FastWAM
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

权重/Wan 组件/ActionDiT backbone 的一次性准备见 FastWAM 仓库
`docs/cobotmagic_fastwam_inference.md`。chunk 长度、去噪步数、重规划间隔都是服务端
参数；客户端只负责逐帧发观测、收一步 32D 动作。

#### 控制端

```bash
# 1) 只看 spec
python run_fastwam_native_client.py --spec-only

# 2) reset 握手 + 一帧零观测
python scripts/probe_policy_server.py --kind fastwam-native --host <ip> --port 8001 \
    --infer --instruction "<训练指令原文>"

# 3) 连硬件但不下发动作
python run_fastwam_native_client.py --host <ip> --port 8001 \
    --instruction "<训练指令原文>" --dry-run

# 4) 正式运行（10 Hz）
python run_fastwam_native_client.py --host <ip> --port 8001 \
    --instruction "<训练指令原文>" \
    --fps 10 --rollout-steps 200 --record
```

- `--instruction` 默认是 items-handover 训练指令；训练用什么就发什么。
- 原生服务端有状态，只支持 `chunk_sync`；客户端每步串行调用 `select_action`。
- 中断后客户端自动 `reset`，清掉服务端队列里剩下的动作。

---

## 4. 参数速查

| 目标 | 调整 |
| --- | --- |
| 推理太慢、动作断续 | `streaming` + 提高 `--inference-rate`（需服务端跟得上） |
| 新旧 chunk 切换抖动 | 增大 `--min-smooth-steps`，减小 `--latency-k` |
| 动作滞后明显 | 增大 `--latency-k`（丢弃新 chunk 前缀） |
| 夹爪不开/不闭 | 先试 `--action-gripper binary` 或 `--gripper_threshold 0.5` |
| 夹爪方向反 | 检查训练数据夹爪语义；`policy` vs `meters` vs `old` |
| 手臂动作过大 | 降低 `--joint-speed-percent`（默认 50） |
| 单次推理超时 | FastWAM `--request-timeout 300`；检查服务端显存 |
| FastWAM 原生 chunk 边界卡顿 | 增大服务端 `--replan-steps` 或降低 `--num-inference-steps` |
| FastWAM 原生握手失败 | 端口上是 openpi/HTTP，不是 `fastwam_serve.py`；核对端口与隧道 |
| FastWAM 原生被 1011 断开 | 服务端处理器抛异常：看服务器终端 traceback；常见显存不足 / ckpt-stats 不匹配 |

---

## 5. 正式运行前检查清单

- [ ] `python -m unittest discover -s tests -v` 全绿
- [ ] `probe_policy_server.py` 对应模式均 `infer_ok`（pi05 / fastwam / fastwam-native）
- [ ] `--dry-run` 的 `first_action` 量纲正常（关节 rad，夹爪 0–1）
- [ ] FastWAM 原生：dry-run 的关节指令与当前关节量级/方向一致（绝对 vs 增量）
- [ ] 初始位姿 `--init-joints` 与训练数据首帧接近
- [ ] 急停可达；现场无人进入机械臂工作空间
- [ ] `--record` 开启，便于复盘
- [ ] 先短程（100–200 步）跑通，再放开 `--rollout-steps`
