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

> 当前客户端对应比赛环境的 FastWAM HTTP 服务（`POST /infer`，14D action）。
> 若服务器跑的是 `BdttK/FastWAM` 原生 `fastwam_serve.py`（msgpack WebSocket，
> 通常是 :8001 或你启动时指定的端口；32D action），不要使用本节命令，需先补原生客户端。
> 注意当前 openpi 已占用 8001，两个服务不要抢同一端口。

### 服务器

```bash
cd <fastwam_repo>
python scripts/server.py \
    --checkpoint <ckpt>/checkpoints/weights/step_xxx.pt \
    --port 8765
```

### 控制端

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

---

## 5. 正式运行前检查清单

- [ ] `python -m unittest discover -s tests -v` 全绿
- [ ] `probe_policy_server.py` 两种模式均 `infer_ok`
- [ ] `--dry-run` 的 `first_action` 量纲正常（关节 rad，夹爪 0–1）
- [ ] 初始位姿 `--init-joints` 与训练数据首帧接近
- [ ] 急停可达；现场无人进入机械臂工作空间
- [ ] `--record` 开启，便于复盘
- [ ] 先短程（100–200 步）跑通，再放开 `--rollout-steps`
