"""Tests for the native FastWAM (msgpack WebSocket) Piper client.

These cover the ``scripts/fastwam_serve.py`` protocol only; the competition
HTTP ``/infer`` client is tested in ``test_fastwam_client.py``.
"""

from __future__ import annotations

import contextlib
import io
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = DEPLOY_ROOT / "scripts"
for path in (DEPLOY_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from clients.fastwam_native import (  # noqa: E402
    FASTWAM_NATIVE_ACTION_DIM,
    FASTWAM_NATIVE_DEFAULT_INSTRUCTION,
    FASTWAM_NATIVE_RAW_ACTION_DIM,
    FastWAMNativePiperClient,
    build_select_action_message,
    extract_joint_gripper_action,
    load_fastwam_native_policy_spec,
    pack_message,
    unpack_message,
)
from hardware.schemas import DualPiperState, PiperArmState, RobotSnapshot  # noqa: E402
from mock_policy_server import start_fastwam_native_server, start_pi05_server  # noqa: E402
from rollout.execution import run_chunk_sync_rollout  # noqa: E402
from rollout.support import build_slai_recording_state  # noqa: E402
from run_fastwam_native_client import build_parser  # noqa: E402

JOINT_GRIPPER_INDICES = [0, 1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 20, 21, 22]


def make_arm_state(name: str, offset: float, gripper: float) -> PiperArmState:
    qpos = np.array([offset + 0.1 * index for index in range(6)] + [gripper], dtype=np.float64)
    end_pose = np.array([offset + 0.01, offset + 0.02, offset + 0.03, 0.0, 0.0, 0.0, gripper], dtype=np.float64)
    return PiperArmState(
        name=name,
        can_name=f"can_{name}",
        qpos=qpos,
        qpos_feedback=qpos.copy(),
        qpos_command=qpos.copy(),
        qvel=np.zeros(7, dtype=np.float64),
        effort=np.zeros(7, dtype=np.float64),
        end_pose=end_pose,
        enabled=True,
        status={},
        feedback_hz=100.0,
        status_hz=100.0,
        command_hz=100.0,
    )


def make_snapshot() -> RobotSnapshot:
    images = {
        # BGR inputs, as delivered by the RealSense layer.
        "cam_high": np.full((8, 10, 3), (10, 20, 30), dtype=np.uint8),
        "cam_left_wrist": np.zeros((8, 10, 3), dtype=np.uint8),
        "cam_right_wrist": np.full((8, 10, 3), 64, dtype=np.uint8),
    }
    return RobotSnapshot(
        timestamp_s=1.0,
        state=DualPiperState(
            left=make_arm_state("left", 0.0, 0.02),
            right=make_arm_state("right", 1.0, 0.03),
        ),
        images=images,
    )


class FastWAMNativeSpecTest(unittest.TestCase):
    def test_spec_layout_and_action_extraction(self) -> None:
        spec = load_fastwam_native_policy_spec(instruction="do the task")
        self.assertEqual(spec.state_dim, 32)
        self.assertEqual(spec.action_dim, FASTWAM_NATIVE_ACTION_DIM)
        self.assertEqual(spec.model_action_dim, FASTWAM_NATIVE_RAW_ACTION_DIM)
        self.assertEqual(spec.action_horizon, 1)
        self.assertEqual(spec.default_chunk_size, 1)
        self.assertEqual(spec.image_ids, ("cam_high", "cam_left_wrist", "cam_right_wrist"))
        self.assertEqual(spec.instruction, "do the task")

        raw_action = np.arange(FASTWAM_NATIVE_RAW_ACTION_DIM, dtype=np.float32)
        extracted = extract_joint_gripper_action(raw_action, spec)
        self.assertEqual(extracted.shape, (FASTWAM_NATIVE_ACTION_DIM,))
        np.testing.assert_array_equal(extracted, np.asarray(JOINT_GRIPPER_INDICES, dtype=np.float64))

    def test_action_extraction_rejects_http_or_chunk_shapes(self) -> None:
        spec = load_fastwam_native_policy_spec()
        with self.assertRaisesRegex(ValueError, "HTTP"):
            extract_joint_gripper_action(np.zeros(14, dtype=np.float32), spec)
        with self.assertRaises(ValueError):
            extract_joint_gripper_action(np.zeros((8, 32), dtype=np.float32), spec)

    def test_select_action_message_matches_native_contract(self) -> None:
        spec = load_fastwam_native_policy_spec()
        message = build_select_action_message(
            make_snapshot(),
            instruction="pick up the pen",
            spec=spec,
            state_gripper_encoding="policy",
        )
        self.assertEqual(message["type"], "select_action")
        self.assertEqual(message["task"], "pick up the pen")
        state = message["state"]
        self.assertIsInstance(state, np.ndarray)
        self.assertEqual(state.shape, (32,))
        self.assertEqual(state.dtype, np.float32)
        # policy gripper encoding: meters / 0.10
        self.assertAlmostEqual(float(state[6]), 0.2, places=5)
        self.assertAlmostEqual(float(state[22]), 0.3, places=5)
        images = message["images"]
        self.assertEqual(set(images), {"cam_high", "cam_left_wrist", "cam_right_wrist"})
        for image in images.values():
            self.assertIsInstance(image, np.ndarray)
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(image.shape[2], 3)
        # RealSense BGR -> RGB for the server's PIL decode.
        np.testing.assert_array_equal(images["cam_high"][0, 0], np.array([30, 20, 10], dtype=np.uint8))

    def test_missing_instruction_is_rejected(self) -> None:
        spec = load_fastwam_native_policy_spec()
        with self.assertRaises(ValueError):
            build_select_action_message(make_snapshot(), instruction="   ", spec=spec)

    def test_wire_format_uses_pip_msgpack_numpy_layout(self) -> None:
        import msgpack

        message = build_select_action_message(
            make_snapshot(),
            instruction="x",
            spec=load_fastwam_native_policy_spec(),
        )
        raw = pack_message(message)
        plain = msgpack.unpackb(raw, raw=False, object_hook=lambda obj: obj)
        image = plain["images"]["cam_high"]
        self.assertIsInstance(image, dict)
        self.assertIs(image[b"nd"], True)
        self.assertNotIn(b"__ndarray__", image)
        self.assertEqual(tuple(image[b"shape"]), (8, 10, 3))
        # The same codec reconstructs arrays in both directions.
        decoded = unpack_message(raw)
        self.assertEqual(decoded["images"]["cam_high"].shape, (8, 10, 3))
        self.assertEqual(decoded["state"].dtype, np.float32)
        reply = unpack_message(pack_message({"action": np.zeros(32, dtype=np.float32)}))
        self.assertEqual(reply["action"].shape, (32,))
        self.assertEqual(reply["action"].dtype, np.float32)


class FastWAMNativeProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server, self.thread, self.port = start_fastwam_native_server()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2.0)

    def test_native_roundtrip_select_action(self) -> None:
        client = FastWAMNativePiperClient(
            host="127.0.0.1",
            port=self.port,
            request_timeout_s=5.0,
            connect_timeout_s=2.0,
            instruction="pick up the pen",
        )
        try:
            self.assertTrue(client.probe_server()["ok"])
            actions = client.infer_actions(make_snapshot(), prompt="pick up the pen")
            self.assertEqual(actions.shape, (1, FASTWAM_NATIVE_ACTION_DIM))
            decoded = client.decode_action(actions[0])
            self.assertIn("left", decoded.arms)
            self.assertIn("right", decoded.arms)
            np.testing.assert_allclose(decoded.arms["left"].joint[:6], make_snapshot().state.left.qpos[:6] + 0.001, atol=1e-5)
            self.assertEqual(client.get_server_metadata()["protocol"], "fastwam_native_ws")
        finally:
            client.close()

    def test_server_error_is_surfaced(self) -> None:
        client = FastWAMNativePiperClient(
            host="127.0.0.1",
            port=self.port,
            request_timeout_s=5.0,
            connect_timeout_s=2.0,
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "missing images"):
                client.client.select_action({"type": "select_action", "images": {}, "state": np.zeros(32), "task": "x"})
        finally:
            client.close()


class FastWAMNativeProtocolMismatchTest(unittest.TestCase):
    def test_openpi_server_is_rejected(self) -> None:
        server, thread, port = start_pi05_server(horizon=4, action_dim=14)
        try:
            with self.assertRaisesRegex(RuntimeError, "fastwam_serve"):
                FastWAMNativePiperClient(
                    host="127.0.0.1",
                    port=port,
                    request_timeout_s=5.0,
                    connect_timeout_s=2.0,
                )
        finally:
            server.shutdown()
            thread.join(timeout=2.0)


class FastWAMNativeServerCrashTest(unittest.TestCase):
    def test_server_internal_error_mentions_1011_and_logs(self) -> None:
        from websockets.sync.server import serve

        def handler(ws) -> None:
            for message in ws:
                msg = unpack_message(message)
                if msg.get("type") == "reset":
                    ws.send(pack_message({"ok": True}))
                else:
                    raise RuntimeError("simulated server-side inference failure")

        server = serve(handler, "127.0.0.1", 0, compression=None, max_size=None)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        port = int(server.socket.getsockname()[1])
        client = None
        try:
            client = FastWAMNativePiperClient(
                host="127.0.0.1",
                port=port,
                request_timeout_s=5.0,
                connect_timeout_s=2.0,
            )
            with self.assertRaisesRegex(RuntimeError, "1011"):
                client.infer_actions(make_snapshot(), prompt="x")
            self.assertTrue(client.client.closed)
        finally:
            if client is not None:
                client.close()
            server.shutdown()
            server_thread.join(timeout=2.0)


class FakeArm:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def command_joint_positions(self, joint, *, speed_percent, gripper_effort=None) -> None:
        self.calls.append(np.asarray(joint, dtype=np.float64).copy())


class FakeRobot:
    def __init__(self) -> None:
        self.left = FakeArm()
        self.right = FakeArm()
        self._state = make_snapshot().state

    def read_state(self) -> DualPiperState:
        return self._state


class FakeSource:
    def capture_snapshot(self) -> RobotSnapshot:
        return make_snapshot()


class FastWAMNativeRolloutTest(unittest.TestCase):
    def test_chunk_sync_loop_commands_joints(self) -> None:
        server, thread, port = start_fastwam_native_server()
        client = None
        try:
            client = FastWAMNativePiperClient(
                host="127.0.0.1",
                port=port,
                request_timeout_s=5.0,
                connect_timeout_s=2.0,
                instruction="pick up the pen",
            )
            robot = FakeRobot()
            metrics = run_chunk_sync_rollout(
                client=client,
                source=FakeSource(),
                robot=robot,
                spec=client.spec,
                prompt="pick up the pen",
                rollout_steps=5,
                chunk_size=1,
                fps=0.0,
                recorder=None,
                state_builder=lambda snapshot, spec: build_slai_recording_state(snapshot, spec),
            )
            self.assertFalse(metrics.interrupted)
            self.assertEqual(metrics.executed_steps, 5)
            self.assertEqual(metrics.inferred_chunks, 5)
            self.assertEqual(len(robot.left.calls), 5)
            self.assertEqual(robot.left.calls[0].shape, (7,))
            self.assertTrue(np.isfinite(robot.left.calls[0]).all())
        finally:
            if client is not None:
                client.close()
            server.shutdown()
            thread.join(timeout=2.0)


class FastWAMNativeParserTest(unittest.TestCase):
    def test_parser_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.port, 8001)
        self.assertEqual(args.instruction, FASTWAM_NATIVE_DEFAULT_INSTRUCTION)
        self.assertEqual(args.execution_mode, "chunk_sync")
        self.assertEqual(args.fps, 10.0)
        self.assertEqual(args.state_gripper, "policy")
        self.assertEqual(args.action_gripper, "policy")
        self.assertFalse(args.record)
        self.assertTrue(args.record_dir.endswith("fastwam_native_records"))
        self.assertFalse(hasattr(args, "action_horizon"))
        self.assertFalse(hasattr(args, "num_inference_steps"))
        self.assertFalse(hasattr(args, "endpoint"))

        prompt_alias = parser.parse_args(["--prompt", "hand over the pen"])
        self.assertEqual(prompt_alias.instruction, "hand over the pen")

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--execution-mode", "streaming"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--control-mode", "ee_pose"])


if __name__ == "__main__":
    unittest.main()
