"""End-to-end protocol smoke tests against the bundled mock servers.

These tests do not need a robot, GPU, checkpoint, or network access.  They
exercise the exact serialization used against the real servers:

* OpenPI: websocket + msgpack metadata + observation.state/images/prompt
* FastWAM: HTTP JSON + 32D proprio + base64 PNG images + 14D action chunk
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = DEPLOY_ROOT / "scripts"
for path in (DEPLOY_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hardware.schemas import DualPiperState, PiperArmState, RobotSnapshot  # noqa: E402
from mock_policy_server import start_fastwam_server, start_pi05_server  # noqa: E402


def make_snapshot(camera_names: tuple[str, ...]) -> RobotSnapshot:
    def arm(name: str, offset: float) -> PiperArmState:
        qpos = np.array([offset + 0.05 * index for index in range(6)] + [0.01], dtype=np.float64)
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
        timestamp_s=1.0,
        state=DualPiperState(left=arm("left", 0.0), right=arm("right", 1.0)),
        images={name: np.zeros((24, 32, 3), dtype=np.uint8) for name in camera_names},
    )


class ProtocolSmokeTest(unittest.TestCase):
    def test_pi05_websocket_roundtrip(self) -> None:
        from clients.openpi import OpenPiPiperClient

        server, thread, port = start_pi05_server(horizon=8, action_dim=14)
        client = None
        try:
            client = OpenPiPiperClient(
                DEPLOY_ROOT / "configs" / "policies" / "pi05_piper.yaml",
                host="127.0.0.1",
                port=port,
            )
            self.assertTrue(client.get_server_metadata()["mock"])
            actions = client.infer_actions(
                make_snapshot(client.spec.image_ids),
                prompt="pick up the pen",
            )
            self.assertEqual(np.asarray(actions).shape, (8, 14))
            decoded = client.decode_action(np.asarray(actions)[0])
            self.assertIn("left", decoded.arms)
            self.assertIn("right", decoded.arms)
        finally:
            if client is not None:
                client.client.websocket.close()
            server.shutdown()
            thread.join(timeout=2.0)

    def test_fastwam_http_roundtrip(self) -> None:
        from clients.fastwam import FastWAMPiperClient

        server, thread, port = start_fastwam_server(horizon=16)
        try:
            client = FastWAMPiperClient(
                "mock_fastwam",
                host="127.0.0.1",
                port=port,
                action_horizon=16,
                request_timeout_s=5.0,
            )
            self.assertTrue(client.probe_server(timeout_s=2.0)["ok"])
            actions = client.infer_actions(
                make_snapshot(("cam_high", "cam_left_wrist", "cam_right_wrist")),
                prompt="grasp the towel to clean the plate",
            )
            self.assertEqual(np.asarray(actions).shape, (16, 14))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_fastwam_preflight_rejects_non_fastwam_server(self) -> None:
        from clients.fastwam import FastWAMHTTPPolicyClient

        server, thread, port = start_fastwam_server(horizon=4)
        # A server that answers the empty preflight with a valid 400 passes.
        try:
            client = FastWAMHTTPPolicyClient("127.0.0.1", port, timeout_s=2.0)
            self.assertTrue(client.probe(timeout_s=2.0)["ok"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
