"""Full rollout-loop smoke tests with a fake robot and the mock policy server.

Covers the parts that the protocol tests do not: action decoding + commanding,
chunk_sync looping, and streaming with the temporal-smoothing buffer.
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
from mock_policy_server import start_pi05_server  # noqa: E402
from rollout.execution import run_chunk_sync_rollout, run_temporal_smoothing_rollout  # noqa: E402
from rollout.support import build_slai_recording_state, make_slai_recording_schema  # noqa: E402


def make_arm_state(name: str, offset: float) -> PiperArmState:
    qpos = np.array([offset + 0.05 * index for index in range(6)] + [0.0], dtype=np.float64)
    return PiperArmState(
        name=name,
        can_name=f"can_{name}",
        qpos=qpos,
        qpos_feedback=qpos.copy(),
        qpos_command=qpos.copy(),
        qvel=np.zeros(7, dtype=np.float64),
        effort=np.zeros(7, dtype=np.float64),
        end_pose=np.zeros(7, dtype=np.float64),
        enabled=True,
        status={},
        feedback_hz=100.0,
        status_hz=100.0,
        command_hz=100.0,
    )


class FakeArm:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def command_joint_positions(self, joint, *, speed_percent, gripper_effort=None) -> None:
        self.calls.append(np.asarray(joint, dtype=np.float64).copy())

    def command_end_pose(self, pose, *, speed_percent, gripper_effort=None) -> None:
        raise AssertionError("joints control mode must not call command_end_pose")


class FakeRobot:
    def __init__(self) -> None:
        self.left = FakeArm()
        self.right = FakeArm()
        self._state = DualPiperState(
            left=make_arm_state("left", 0.0),
            right=make_arm_state("right", 1.0),
        )

    def read_state(self) -> DualPiperState:
        return self._state


class FakeSource:
    def capture_snapshot(self) -> RobotSnapshot:
        return RobotSnapshot(
            timestamp_s=0.0,
            state=DualPiperState(
                left=make_arm_state("left", 0.0),
                right=make_arm_state("right", 1.0),
            ),
            images={
                "cam_high": np.zeros((24, 32, 3), dtype=np.uint8),
                "cam_left_wrist": np.zeros((24, 32, 3), dtype=np.uint8),
                "cam_right_wrist": np.zeros((24, 32, 3), dtype=np.uint8),
            },
        )


def state_builder(snapshot, spec):
    return build_slai_recording_state(snapshot, spec, state_gripper_encoding="policy")


class RolloutLoopSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server, self.thread, self.port = start_pi05_server(horizon=8, action_dim=14)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2.0)

    def _client(self):
        from clients.openpi import OpenPiPiperClient

        client = OpenPiPiperClient(
            DEPLOY_ROOT / "configs" / "policies" / "pi05_piper.yaml",
            host="127.0.0.1",
            port=self.port,
        )
        self.addCleanup(client.client.websocket.close)
        return client

    def test_chunk_sync_loop_commands_joints(self) -> None:
        client = self._client()
        robot = FakeRobot()
        spec = client.spec
        metrics = run_chunk_sync_rollout(
            client=client,
            source=FakeSource(),
            robot=robot,
            spec=spec,
            prompt="test",
            rollout_steps=8,
            chunk_size=8,
            fps=0.0,
            recorder=None,
            state_builder=state_builder,
        )
        self.assertFalse(metrics.interrupted)
        self.assertEqual(metrics.executed_steps, 8)
        self.assertEqual(len(robot.left.calls), 8)
        self.assertEqual(len(robot.right.calls), 8)
        self.assertEqual(robot.left.calls[0].shape, (7,))
        self.assertTrue(np.isfinite(robot.left.calls[0]).all())

    def test_streaming_loop_commands_joints(self) -> None:
        client = self._client()
        robot = FakeRobot()
        spec = client.spec
        metrics = run_temporal_smoothing_rollout(
            client=client,
            source=FakeSource(),
            robot=robot,
            spec=spec,
            prompt="test",
            rollout_steps=16,
            chunk_size=8,
            fps=0.0,
            inference_rate=50.0,
            latency_k=0,
            min_smooth_steps=2,
            buffer_max_chunks=4,
            recorder=None,
            state_builder=state_builder,
        )
        self.assertFalse(metrics.interrupted)
        self.assertEqual(metrics.executed_steps, 16)
        self.assertGreater(metrics.inferred_chunks, 0)
        self.assertEqual(len(robot.left.calls), 16)
        self.assertTrue(np.isfinite(robot.left.calls[-1]).all())

    def test_streaming_rtc_loop_commands_joints(self) -> None:
        client = self._client()
        robot = FakeRobot()
        spec = client.spec
        metrics = run_temporal_smoothing_rollout(
            client=client,
            source=FakeSource(),
            robot=robot,
            spec=spec,
            prompt="test",
            rollout_steps=16,
            chunk_size=8,
            fps=50.0,
            inference_rate=50.0,
            latency_k=0,
            min_smooth_steps=2,
            buffer_max_chunks=4,
            rtc_enabled=True,
            rtc_guidance_weight=0.5,
            rtc_margin_steps=1,
            rtc_blend_steps=2,
            rtc_initial_infer_seconds=0.05,
            recorder=None,
            state_builder=state_builder,
        )
        self.assertFalse(metrics.interrupted)
        self.assertEqual(metrics.executed_steps, 16)
        self.assertTrue(metrics.rtc_enabled)
        self.assertGreater(metrics.rtc_chunks, 0)
        self.assertGreater(len(metrics.rtc_prefix_steps), 0)
        self.assertEqual(len(robot.left.calls), 16)

    def test_recording_schema_matches_pi05_contract(self) -> None:
        client = self._client()
        schema = make_slai_recording_schema(client.spec, "joints")
        self.assertEqual(schema.camera_names, ("cam_high", "cam_left_wrist", "cam_right_wrist"))
        self.assertEqual(len(schema.action_names), 14)
        self.assertEqual(len(schema.state_names), 32)


if __name__ == "__main__":
    unittest.main()
