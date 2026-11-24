# 上传说明

本仓库是 `/home/lee/gk/deployment` 的源码快照（含 34 项离线测试）。

包含三种真机推理入口：

- `run_pi05_client.py`：OpenPI pi0/pi0.5（WebSocket + msgpack）
- `run_fastwam_client.py`：比赛环境 FastWAM（HTTP `POST /infer`）
- `run_fastwam_native_client.py`：`BdttK/FastWAM` 原生 `scripts/fastwam_serve.py`
  （msgpack WebSocket、有状态逐帧 `select_action`、pip `msgpack-numpy` 线格式）

未上传：

- `.venv/`：本地运行环境
- `artifacts/`：真机录像、npz、dry-run 产物
- `__pycache__/`、`*.pyc`

注意：`README.md`、`docs/` 与 `configs/` 中包含本机相机序列号、内部服务器 IP
和 SSH 隧道地址，因此仓库保持 private。
