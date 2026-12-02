# 客户端 ↔ 服务端报文协议

本文件描述 `gk` 客户端实际发送/接收的精确内容。写服务端适配层或排查
“维度不对/键不对”时以本文件为准。

---

## 1. OpenPI pi0 / pi0.5（WebSocket）

与 openpi `scripts/serve_policy.py` 完全一致，使用 msgpack + numpy 扩展编码
（数组以 `{b"__ndarray__": True, b"data": ..., b"dtype": ..., b"shape": ...}` 形式传输）。

### 1.1 连接

```
ws://<host>:<port>
```

若服务端启用 API key，客户端额外发送请求头：

```
Authorization: Api-Key <api_key>
```

连接建立后，服务端**先发送一条** msgpack 消息作为 metadata，客户端读取后才开始推理。

### 1.2 请求（每帧/chunk 一次）

默认 `payload_format: repacked`（`pi05_piper` 实测可用）：

| 键 | 类型 | 说明 |
| --- | --- | --- |
| `state` | `float64[state_dim]` | 默认 32D，见 §4 |
| `images` | `dict[str, np.ndarray]` | 三个相机，值见下 |
| `images.cam_high` | `uint8[3,H,W]` | RGB，CHW（`image_layout: chw`） |
| `images.cam_left_wrist` | `uint8[3,H,W]` | 同上 |
| `images.cam_right_wrist` | `uint8[3,H,W]` | 同上 |
| `prompt` | `str` | 语言指令 |
| `rtc` | `dict` | 可选，见 §1.2.1 |

> 为什么不是 `observation.state` / `observation.images.*`：
> openpi 的 `serve_policy.py` 调用 `create_trained_policy()` 时**不传**
> 训练配置里的 repack transform，服务端直接执行 `PiperInputs`。
> 因此客户端必须发送 repack 之后的键。`configs/policies/pi05_piper.yaml`
> 的 `payload_format: repacked` 就是为此；`dataset` 仅用于会自行 repack 的旧服务端。

#### 1.2.1 RTC（Real-Time Chunking）可选字段

服务端 metadata 里带 `"rtc": true` 时，客户端可随每个请求发送：

```python
"rtc": {
    "action_prefix": np.ndarray[float32, (K, 14)],  # 推理期间将要执行的上一 chunk 动作
    "prefix_len": K,                                # 前 K 步被约束
    "guidance_weight": 0.5,                         # 0..1，1 = 硬冻结
}
```

服务端在流匹配去噪的每一步把 prefix 位置替换为“加噪后的干净 prefix”，并把
这些位置的速度软性拉向 `noise - action_prefix`。返回 `actions` 中对前 K 步的
预测与旧动作一致，客户端据此丢弃已执行的 K 步（实际执行步数）后继续执行新
chunk，从而消除 chunk 边界的停顿/跳变。旧服务端不支持该字段，客户端默认
`--rtc auto` 只在 metadata 声明支持时发送。

**`pi05_piper`（BdttK/openpi）的实际约定**：

- state 发 32D，服务端 `PiperInputs` 取 `[0:6, 6, 16:22, 22]` 成 14D，ee 被丢弃；
- 图像发 **CHW**（`image_layout: chw`），服务端 `PiperInputs` 转 HWC，再 resize 到 224；
- 响应 `actions` 为 14D；客户端默认只执行前 8 步。

### 1.3 响应

```python
{"actions": np.ndarray[float, (horizon, action_dim)]}
```

也兼容 `{"action": ...}`。`action_dim` 默认 14（见 §5）；`horizon` 通常为 50。
客户端只取前 `action_space` 维度，剩余 padding 会被忽略。

### 1.4 可选：预测视频

客户端在录制结束时会发送：

```python
{"_request": "get_predicted_video", "session_id": "<id>"}
```

服务端若不支持，返回 `{}` 或报错即可，客户端会捕获并跳过。

---

## 2. FastWAM（HTTP JSON）

### 2.1 请求

```
POST http://<host>:<port>/infer
Content-Type: application/json
```

```json
{
  "images": {
    "cam_high": "<base64 PNG>",
    "cam_left_wrist": "<base64 PNG>",
    "cam_right_wrist": "<base64 PNG>"
  },
  "proprio": [32 个 float],
  "instruction": "grasp the towel to clean the plate",
  "action_horizon": 32,
  "num_inference_steps": 7,
  "seed": 3,
  "session_id": "fastwam_20261123_221500"
}
```

- `num_inference_steps` / `seed` / `session_id` 为可选。
- `images` 的三路键名固定；图像为 RGB 编码的 PNG（base64，无 data URL 前缀）。
- 预检：客户端会先 POST 空对象 `{}`，期望服务端返回 **HTTP 400 且响应体包含
  `images`**。这用于在触碰硬件前确认端口上确实是 FastWAM 服务。

### 2.2 响应

```json
{
  "action": [[14 个 float], ...],
  "action_horizon": 32,
  "predicted_video_b64": "<可选，base64 mp4>"
}
```

`action` 也可以是 `actions` 键；每帧顺序见 §5。

---

## 3. FastWAM 原生（msgpack WebSocket，`fastwam_serve.py`）

与 `BdttK/FastWAM` 的 `scripts/fastwam_serve.py` 完全一致，默认端口 **8001**。
这是**有状态**的逐帧协议，与 §2 的 HTTP `/infer` 互不兼容；客户端入口是
`run_fastwam_native_client.py`（`clients/fastwam_native.py`）。

### 3.1 连接与 reset

```
ws://<host>:<port>
```

服务端连接后**不主动发 metadata**。客户端先发一条 reset 作为握手，同时清空
服务端残留的 chunk 队列（每轮 rollout 开始前、被打断后都要发）：

| 方向 | 报文 |
| --- | --- |
| client → server | `{"type": "reset"}` |
| server → client | `{"ok": true, "rtc": true}` |

若端口上其实是 openpi（§1）或 HTTP 服务（§2），客户端会在握手阶段直接报
协议错误，不会把错误的报文发到硬件链路里。

### 3.2 select_action（每个控制步一次）

| 键 | 类型 | 说明 |
| --- | --- | --- |
| `type` | `str` | 固定 `"select_action"` |
| `images` | `dict[str, uint8 HWC]` | 三路 **RGB** 原始帧，键名见 §6 |
| `state` | `float32[32]` | 布局见 §4 |
| `task` | `str` | 训练指令文本；服务端包成 `DEFAULT_PROMPT.format(task=...)` |
| `fps` | `float` | 可选。控制频率，RTC 服务端用它把 prefix 长度换算成推理延迟步数 |

服务端（`--rtc`，默认开）在后台预取下一个 chunk，队列里剩余动作不足时提前推理；
推理期间客户端继续执行队列里的动作，新 chunk 以这些动作为 prefix 做 inpainting
条件化，到达后跳过推理期间已执行的动作，因此 chunk 边界不再停顿/跳变。
`--no-rtc` 恢复旧行为：每 `--replan-steps` 次调用同步推理一次，调用会阻塞。

### 3.3 响应

```python
{"action": np.float32[32]}   # 一步；每臂 16 维，布局同 §4 的 state
```

客户端用 `[0:6, 6, 16:22, 22]` 从 32D 中抽出 14D 关节+夹爪（§5）后下发。
服务端返回 `{"error": "..."}` 时客户端抛 `RuntimeError`。
原生协议没有 HTTP 版的可选 `predicted_video_b64`；要看想象视频，用服务端
`--visualize-future` 落盘。

---

## 4. State 向量布局（默认 `ids: all`, `ee_rotation: rot6d`）

共 32 维，左右臂各 16 维：

| 下标（每臂内） | 含义 | 单位 |
| --- | --- | --- |
| 0–5 | 6 个关节角 | rad |
| 6 | 夹爪开度 | 默认 0–1 归一化（`--state-gripper policy`） |
| 7–9 | 末端位置 x,y,z | m |
| 10–15 | 末端姿态 rot6d | 旋转矩阵前两列按行展平 |

整向量顺序：`left[0:16] + right[16:32]`。

夹爪编码（`--state-gripper`）：

| 取值 | 含义 |
| --- | --- |
| `policy` | 硬件米制开口 / 0.10 m，即 0–1（默认） |
| `meters` | 原始米制开口 |
| `old` | 历史 70_000 量纲 |

---

## 5. Action 向量布局（默认 `ids: joint_gripper`）

共 14 维，左右臂各 7 维：

| 下标（每臂内） | 含义 | 单位 |
| --- | --- | --- |
| 0–5 | 目标关节角 | rad |
| 6 | 夹爪命令 | 默认 0–1（`--action-gripper policy`） |

整向量顺序：`left[0:7] + right[7:14]`。

夹爪编码（`--action-gripper`）：

| 取值 | 含义 |
| --- | --- |
| `policy` | 0–1 -> 米制开口（乘 0.10 m）（默认） |
| `meters` | 直接按米制开口解释 |
| `binary` | ≥ 0.5 全开，否则全闭 |
| `old` | 历史 70_000 量纲 |

若配置 `--gripper_threshold` / `--gripper_lower` / `--gripper_upper`，夹爪会被二值化，
并可配合 `--gripper-action-frames` 做多帧平滑开合。

`control_mode=ee_pose` 时 action 需包含 `ee_pos + ee_rot + gripper`
（`ids: ee_gripper`），布局与 state 的对应字段一致。

---

## 6. 图像与相机

- RealSense 采集为 BGR（`rs.format.bgr8`）。
- 发往 pi0.5 前转为 RGB；FastWAM 编码 PNG 时转回 BGR 再 `cv2.imencode`，保证服务端
  解码得到 RGB。
- FastWAM 原生协议直接发 RGB HWC `uint8` 数组；服务端 `fastwam_serve.py` 自己拼成
  `[384, 320]` 网格（cam_high 上、左右腕下），客户端不做缩放。
- 默认 640×480@30fps；服务端若要求其他分辨率，在服务端预处理，客户端不做缩放。
