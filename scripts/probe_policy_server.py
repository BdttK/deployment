#!/usr/bin/env python3
"""Probe a remote policy server without touching the robot.

Examples::

    # OpenPI pi0/pi0.5: connect and print server metadata only
    python scripts/probe_policy_server.py --kind pi05 --host 192.168.1.50 --port 8000

    # Also send one dummy observation and print the returned action shape
    python scripts/probe_policy_server.py --kind pi05 --host 192.168.1.50 --port 8000 \
        --infer --policy-config configs/policies/pi05_piper.yaml --prompt "fold the cloth"

    # FastWAM: empty-payload preflight (matches the client's default check)
    python scripts/probe_policy_server.py --kind fastwam --host 192.168.1.50 --port 8765

    # FastWAM full dummy inference
    python scripts/probe_policy_server.py --kind fastwam --host 192.168.1.50 --port 8765 \
        --infer --prompt "grasp the towel to clean the plate"

    # FastWAM native (scripts/fastwam_serve.py): reset handshake + one dummy select_action
    python scripts/probe_policy_server.py --kind fastwam-native --host 192.168.1.50 --port 8001 \
        --infer --instruction "Pick up the pen, hand it over to the other arm and then place it in to the pen holder"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from hardware.schemas import DualPiperState, PiperArmState, RobotSnapshot  # noqa: E402


def zero_snapshot(camera_names: tuple[str, ...], width: int = 640, height: int = 480) -> RobotSnapshot:
    def arm(name: str, offset: float) -> PiperArmState:
        qpos = np.array([offset] * 6 + [0.0], dtype=np.float64)
        return PiperArmState(
            name=name,
            can_name=f"can_{name}",
            qpos=qpos,
            qpos_feedback=qpos.copy(),
            qpos_command=qpos.copy(),
            qvel=np.zeros(7, dtype=np.float64),
            effort=np.zeros(7, dtype=np.float64),
            end_pose=np.zeros(7, dtype=np.float64),
            enabled=False,
            status={},
            feedback_hz=0.0,
            status_hz=0.0,
            command_hz=0.0,
        )

    return RobotSnapshot(
        timestamp_s=0.0,
        state=DualPiperState(left=arm("left", 0.0), right=arm("right", 1.0)),
        images={name: np.zeros((height, width, 3), dtype=np.uint8) for name in camera_names},
    )


def probe_pi05(args: argparse.Namespace) -> None:
    from clients.openpi import OpenPiPiperClient, load_piper_policy_spec, spec_summary

    spec_path = args.policy_config or str(DEPLOY_ROOT / "configs" / "policies" / "pi05_piper.yaml")
    spec = load_piper_policy_spec(spec_path)
    print(json.dumps({"spec": spec_summary(spec)}, indent=2), flush=True)

    client = OpenPiPiperClient(
        spec_path,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
    )
    print(json.dumps({"server_metadata": client.get_server_metadata()}, indent=2), flush=True)
    if not args.infer:
        return

    prompt = args.prompt or getattr(spec, "prompt", None)
    if not prompt:
        raise SystemExit("--infer requires --prompt (or default_prompt in the policy spec)")
    snapshot = zero_snapshot(spec.image_ids, width=args.width, height=args.height)
    actions = client.infer_actions(snapshot, prompt=prompt)
    print(
        json.dumps(
            {
                "infer_ok": True,
                "action_chunk_shape": list(np.asarray(actions).shape),
                "first_action": np.asarray(actions, dtype=float)[0].round(5).tolist(),
            },
            indent=2,
        ),
        flush=True,
    )


def probe_fastwam(args: argparse.Namespace) -> None:
    from clients.fastwam import FastWAMHTTPPolicyClient

    if not args.infer:
        client = FastWAMHTTPPolicyClient(args.host, args.port, timeout_s=args.timeout)
        print(json.dumps({"server_preflight": client.probe(timeout_s=args.timeout)}, indent=2), flush=True)
        return

    from clients.fastwam import FastWAMPiperClient

    if not args.prompt:
        raise SystemExit("--infer requires --prompt")
    client = FastWAMPiperClient(
        "probe",
        host=args.host,
        port=args.port,
        request_timeout_s=args.timeout,
        action_horizon=args.action_horizon,
    )
    snapshot = zero_snapshot(("cam_high", "cam_left_wrist", "cam_right_wrist"), width=args.width, height=args.height)
    actions = client.infer_actions(snapshot, prompt=args.prompt)
    print(
        json.dumps(
            {
                "infer_ok": True,
                "action_chunk_shape": list(np.asarray(actions).shape),
                "first_action": np.asarray(actions, dtype=float)[0].round(5).tolist(),
            },
            indent=2,
        ),
        flush=True,
    )


def probe_fastwam_native(args: argparse.Namespace) -> None:
    from clients.fastwam_native import (
        FASTWAM_NATIVE_DEFAULT_INSTRUCTION,
        FastWAMNativePiperClient,
    )
    from clients.specs import decoded_action_summary

    instruction = args.instruction or args.prompt or FASTWAM_NATIVE_DEFAULT_INSTRUCTION
    client = FastWAMNativePiperClient(
        host=args.host,
        port=args.port,
        request_timeout_s=args.timeout,
        connect_timeout_s=min(5.0, args.timeout),
        instruction=instruction,
    )
    try:
        print(json.dumps({"server_metadata": client.get_server_metadata()}, indent=2), flush=True)
        print(json.dumps({"server_preflight": client.probe_server()}, indent=2), flush=True)
        if not args.infer:
            return
        snapshot = zero_snapshot(
            ("cam_high", "cam_left_wrist", "cam_right_wrist"),
            width=args.width,
            height=args.height,
        )
        actions = client.infer_actions(snapshot, prompt=instruction)
        print(
            json.dumps(
                {
                    "infer_ok": True,
                    "instruction": instruction,
                    "action_shape": list(np.asarray(actions).shape),
                    "first_action": np.asarray(actions, dtype=float)[0].round(5).tolist(),
                    "decoded": decoded_action_summary(client.decode_action(np.asarray(actions)[0])),
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        try:
            client.reset_session()
        except Exception:
            pass
        client.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["pi05", "fastwam", "fastwam-native"], required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None, help="Default: 8000 for pi05, 8765 for fastwam, 8001 for fastwam-native.")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--infer", action="store_true", help="Send one dummy observation and print the action shape.")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--instruction", default=None, help="fastwam-native: instruction text sent as `task`.")
    parser.add_argument("--policy-config", default=None, help="pi05: local policy spec path.")
    parser.add_argument("--api-key", default=None, help="pi05: openpi server API key if enabled.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--action-horizon", type=int, default=32, help="fastwam: action_horizon to request.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.port is None:
        args.port = {"pi05": 8000, "fastwam": 8765, "fastwam-native": 8001}[args.kind]
    if args.kind == "pi05":
        probe_pi05(args)
    elif args.kind == "fastwam":
        probe_fastwam(args)
    else:
        probe_fastwam_native(args)


if __name__ == "__main__":
    main()
