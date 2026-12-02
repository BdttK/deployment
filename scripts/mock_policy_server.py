#!/usr/bin/env python3
"""Local mock policy servers for connectivity / payload smoke tests.

These are NOT models.  They validate that the robot-side client, network,
serialization, and action decoding work end to end before you connect the
real GPU server.

    # FastWAM HTTP protocol on :8765
    python scripts/mock_policy_server.py --kind fastwam

    # FastWAM native msgpack WebSocket protocol on :8001
    python scripts/mock_policy_server.py --kind fastwam-native

    # OpenPI websocket protocol on :8000
    python scripts/mock_policy_server.py --kind pi05

    # Both at once
    python scripts/mock_policy_server.py --kind both

Then, from another terminal::

    python scripts/probe_policy_server.py --kind pi05 --infer --prompt "test"
    python scripts/probe_policy_server.py --kind fastwam --infer --prompt "test"
    python scripts/probe_policy_server.py --kind fastwam-native --infer --instruction "test"
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
from typing import Any

import numpy as np

DEPLOY_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from clients import msgpack_numpy  # noqa: E402
from clients.fastwam_native import pack_message, unpack_message  # noqa: E402


def mock_action_chunk(horizon: int, action_dim: int) -> np.ndarray:
    t = np.arange(horizon, dtype=np.float64)[:, None]
    return 0.01 * np.sin(t * np.linspace(0.1, 1.0, action_dim)[None, :]).astype(np.float64)


# ---------------------------------------------------------------------------
# FastWAM HTTP
# ---------------------------------------------------------------------------


class FastWAMMockHandler(BaseHTTPRequestHandler):
    horizon: int = 32
    action_dim: int = 14

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._reply(400, {"error": "invalid JSON"})
            return

        if payload.get("_request") == "get_predicted_video":
            self._reply(200, {})
            return
        if not isinstance(payload.get("images"), dict):
            # Match the real server's preflight contract.
            self._reply(
                400,
                {"error": "`images` (object with cam_high/cam_left_wrist/cam_right_wrist) is required."},
            )
            return
        if len(payload.get("proprio", [])) != 32:
            self._reply(400, {"error": "`proprio` must be a 32D list"})
            return
        if not isinstance(payload.get("instruction"), str):
            self._reply(400, {"error": "`instruction` is required"})
            return

        horizon = int(payload.get("action_horizon", self.horizon))
        chunk = mock_action_chunk(horizon, self.action_dim)
        self._reply(
            200,
            {
                "action": chunk.tolist(),
                "action_horizon": horizon,
                "instruction": payload["instruction"],
                "mock": True,
            },
        )

    def log_message(self, fmt: str, *args: object) -> None:
        return


def start_fastwam_server(host: str = "127.0.0.1", port: int = 0, *, horizon: int = 32) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    handler = type("BoundFastWAMMockHandler", (FastWAMMockHandler,), {"horizon": horizon})
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, int(server.server_address[1])


# ---------------------------------------------------------------------------
# FastWAM native (msgpack WebSocket, scripts/fastwam_serve.py)
# ---------------------------------------------------------------------------

NATIVE_IMAGE_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def mock_native_action(state: np.ndarray | None = None) -> np.ndarray:
    """One plausible 32D action in the dataset layout (2 arms x 16)."""
    action = np.zeros(32, dtype=np.float32)
    if state is not None:
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.size == 32:
            action[:6] = state[:6] + 0.001
            action[16:22] = state[16:22] + 0.001
    rot6d_identity = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    for base in (0, 16):
        action[base + 7 : base + 10] = 0.0
        action[base + 10 : base + 16] = rot6d_identity
        action[base + 6] = 0.5
    return action


def make_fastwam_native_handler():
    def handler(ws: Any) -> None:
        try:
            for message in ws:
                msg = unpack_message(message)
                if not isinstance(msg, dict):
                    ws.send(pack_message({"error": "message must be a mapping"}))
                    continue
                message_type = msg.get("type")
                if message_type == "reset":
                    ws.send(pack_message({"ok": True}))
                    continue
                if message_type != "select_action":
                    ws.send(pack_message({"error": f"unknown message type {message_type!r}"}))
                    continue

                images = msg.get("images")
                if not isinstance(images, dict):
                    ws.send(pack_message({"error": "`images` must be an object"}))
                    continue
                missing = [key for key in NATIVE_IMAGE_KEYS if key not in images]
                if missing:
                    ws.send(pack_message({"error": f"missing images {missing}"}))
                    continue
                bad_image = [
                    key
                    for key, image in images.items()
                    if np.asarray(image).ndim != 3 or np.asarray(image).shape[-1] != 3
                ]
                if bad_image:
                    ws.send(pack_message({"error": f"images must be HWC RGB uint8: {bad_image}"}))
                    continue
                state = msg.get("state")
                if state is None or np.asarray(state).size != 32:
                    ws.send(pack_message({"error": "`state` must be a 32D vector"}))
                    continue
                task = msg.get("task")
                if not isinstance(task, str) or not task.strip():
                    ws.send(pack_message({"error": "`task` (instruction) must be a non-empty string"}))
                    continue

                ws.send(pack_message({"action": mock_native_action(np.asarray(state))}))
        except Exception:
            return

    return handler


def start_fastwam_native_server(host: str = "127.0.0.1", port: int = 0):
    from websockets.sync.server import serve

    server = serve(make_fastwam_native_handler(), host, port, compression=None, max_size=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, int(server.socket.getsockname()[1])


# ---------------------------------------------------------------------------
# OpenPI websocket
# ---------------------------------------------------------------------------


def make_pi05_handler(horizon: int = 50, action_dim: int = 14, metadata: dict[str, Any] | None = None):
    metadata = metadata or {"server": "mock-openpi", "config": "mock_pi05_piper", "mock": True}

    def handler(ws: Any) -> None:
        ws.send(msgpack_numpy.packb(metadata))
        try:
            for message in ws:
                obs = msgpack_numpy.unpackb(message)
                if not isinstance(obs, dict):
                    ws.send("error: observation must be a dict")
                    continue
                if obs.get("_request") == "get_predicted_video":
                    ws.send(msgpack_numpy.packb({}))
                    continue
                # Accept both the openpi post-repack layout (state/images/prompt)
                # and the legacy dataset layout (observation.state / observation.images.*).
                state = obs.get("state", obs.get("observation.state"))
                images = obs.get("images")
                if state is None:
                    ws.send("error: missing state (or observation.state)")
                    continue
                if not isinstance(images, dict):
                    ws.send("error: missing images dict")
                    continue
                missing = {"cam_high", "cam_left_wrist", "cam_right_wrist"} - set(images)
                if missing:
                    ws.send(f"error: missing images {sorted(missing)}")
                    continue
                if not isinstance(obs.get("prompt"), str):
                    ws.send("error: missing prompt")
                    continue
                if len(state) != 32:
                    ws.send(f"error: expected 32D state, got {len(state)}")
                    continue
                rtc = obs.get("rtc")
                if rtc is not None:
                    # Validate the RTC request shape like the real openpi server does.
                    if not isinstance(rtc, dict) or "action_prefix" not in rtc:
                        ws.send("error: rtc must be a dict with action_prefix")
                        continue
                    prefix = np.asarray(rtc["action_prefix"])
                    if prefix.ndim != 2 or prefix.shape[-1] != action_dim:
                        ws.send(f"error: rtc action_prefix must be (K, {action_dim}), got {prefix.shape}")
                        continue
                    guidance = float(rtc.get("guidance_weight", 0.5))
                    if not 0.0 <= guidance <= 1.0:
                        ws.send("error: rtc guidance_weight must be in [0, 1]")
                        continue
                ws.send(
                    msgpack_numpy.packb(
                        {
                            "action": mock_action_chunk(horizon, action_dim),
                            "mock": True,
                        }
                    )
                )
        except Exception:
            return

    return handler


def start_pi05_server(host: str = "127.0.0.1", port: int = 0, *, horizon: int = 50, action_dim: int = 14):
    from websockets.sync.server import serve

    server = serve(make_pi05_handler(horizon=horizon, action_dim=action_dim), host, port, compression=None, max_size=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, int(server.socket.getsockname()[1])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["pi05", "fastwam", "fastwam-native", "both"], required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--pi05-port", type=int, default=8000)
    parser.add_argument("--fastwam-port", type=int, default=8765)
    parser.add_argument("--fastwam-native-port", type=int, default=8001)
    parser.add_argument("--pi05-horizon", type=int, default=50)
    parser.add_argument("--fastwam-horizon", type=int, default=32)
    parser.add_argument("--action-dim", type=int, default=14)
    args = parser.parse_args()

    stop_events: list[Any] = []
    if args.kind in {"pi05", "both"}:
        server, thread, port = start_pi05_server(
            args.host, args.pi05_port, horizon=args.pi05_horizon, action_dim=args.action_dim
        )
        print(f"Mock OpenPI pi0.5 websocket server listening on ws://{args.host}:{port}", flush=True)
        stop_events.append((server, thread))
    if args.kind in {"fastwam", "both"}:
        server, thread, port = start_fastwam_server(args.host, args.fastwam_port, horizon=args.fastwam_horizon)
        print(f"Mock FastWAM HTTP server listening on http://{args.host}:{port}/infer", flush=True)
        stop_events.append((server, thread))
    if args.kind == "fastwam-native":
        server, thread, port = start_fastwam_native_server(args.host, args.fastwam_native_port)
        print(f"Mock FastWAM native websocket server listening on ws://{args.host}:{port}", flush=True)
        stop_events.append((server, thread))

    print("Press Ctrl-C to stop.", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nStopping mock servers.", flush=True)
    finally:
        for server, thread in stop_events:
            server.shutdown()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
