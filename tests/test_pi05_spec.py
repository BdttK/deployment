from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from clients.openpi import (
    PI05_DEFAULT_POLICY_CONFIG,
    build_policy_payload,
    load_piper_policy_spec,
    load_policy_spec_file,
)
from hardware.schemas import DualPiperState, PiperArmState, RobotSnapshot
from run_pi05_client import build_parser, resolve_spec_source

DEPLOY_ROOT = Path(__file__).resolve().parents[1]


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
    return RobotSnapshot(
        timestamp_s=1.0,
        state=DualPiperState(
            left=make_arm_state("left", 0.0, 0.02),
            right=make_arm_state("right", 1.0, 0.03),
        ),
        images={
            "cam_high": np.zeros((8, 10, 3), dtype=np.uint8),
            "cam_left_wrist": np.full((8, 10, 3), 32, dtype=np.uint8),
            "cam_right_wrist": np.full((8, 10, 3), 64, dtype=np.uint8),
        },
    )


class Pi05SpecTest(unittest.TestCase):
    def test_default_policy_config(self) -> None:
        path = DEPLOY_ROOT / PI05_DEFAULT_POLICY_CONFIG
        spec = load_policy_spec_file(path)
        self.assertEqual(spec.train_config_name, "pi05_piper")
        self.assertEqual(spec.state_dim, 32)
        self.assertEqual(spec.action_dim, 14)
        self.assertEqual(spec.action_horizon, 50)
        self.assertEqual(spec.image_ids, ("cam_high", "cam_left_wrist", "cam_right_wrist"))
        self.assertEqual(spec.image_key_map["cam_high"], "observation.images.cam_high")
        self.assertEqual(spec.image_layout, "chw")
        self.assertEqual(spec.default_chunk_size, 8)
        self.assertIn("pen holder", spec.prompt)

        from rollout.execution import resolve_chunk_size

        self.assertEqual(resolve_chunk_size(spec, None), 8)
        self.assertEqual(resolve_chunk_size(spec, 12), 12)

    def test_payload_contract(self) -> None:
        spec = load_policy_spec_file(DEPLOY_ROOT / PI05_DEFAULT_POLICY_CONFIG)
        payload = build_policy_payload(
            make_snapshot(),
            prompt="pick up the pen",
            spec=spec,
            state_gripper_encoding="meters",
        )
        self.assertEqual(payload["prompt"], "pick up the pen")
        self.assertEqual(np.asarray(payload["state"]).shape, (32,))
        self.assertNotIn("observation.state", payload)
        images = payload["images"]
        self.assertEqual(set(images), set(spec.image_ids))
        for key in (
            "cam_high",
            "cam_left_wrist",
            "cam_right_wrist",
        ):
            self.assertIn(key, images)
            # pi05_piper's PiperInputs expects CHW.
            self.assertEqual(np.asarray(images[key]).shape, (3, 8, 10))
            self.assertEqual(np.asarray(images[key]).dtype, np.uint8)

    def test_custom_image_keys_and_gripper_preset(self) -> None:
        data = {
            "name": "custom",
            "action_horizon": 16,
            "state_space": {"ids": "joints", "arms": "dual", "ee_rotation": "rpy"},
            "action_space": {
                "ids": "joint_gripper",
                "arms": "dual",
                "ee_rotation": "rpy",
                "gripper": {"type": "01", "threshold": 0.5, "full_width": 0.09},
            },
            "image_space": {"ids": ["cam_high"]},
            "image_keys": {"cam_high": "observation.images.top"},
            "default_prompt": "fold the cloth",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            spec = load_policy_spec_file(path)
        self.assertEqual(spec.state_dim, 14)
        self.assertEqual(spec.action_dim, 14)
        self.assertEqual(spec.image_ids, ("cam_high",))
        self.assertEqual(spec.image_key_map, {"cam_high": "observation.images.top"})
        self.assertAlmostEqual(spec.action_space.gripper.full_width, 0.09)
        self.assertEqual(spec.prompt, "fold the cloth")
        self.assertEqual(spec.image_layout, "hwc")
        self.assertEqual(spec.payload_format, "repacked")

    def test_dataset_payload_format_is_available(self) -> None:
        data = {
            "name": "legacy",
            "state_space": {"ids": "all"},
            "action_space": {"ids": "joint_gripper"},
            "image_space": {"ids": ["cam_high"]},
            "image_keys": {"cam_high": "observation.images.top"},
            "payload_format": "dataset",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            spec = load_policy_spec_file(path)
        payload = build_policy_payload(make_snapshot(), prompt="p", spec=spec)
        self.assertIn("observation.state", payload)
        self.assertIn("observation.images.top", payload)
        self.assertNotIn("state", payload)

    def test_parser_and_spec_resolution(self) -> None:
        parser = build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.port, 8000)
        self.assertEqual(args.execution_mode, "streaming")
        self.assertEqual(args.rtc, "auto")
        self.assertEqual(args.state_gripper, "policy")
        self.assertEqual(args.action_gripper, "policy")
        self.assertFalse(args.record)
        source = resolve_spec_source(args)
        self.assertTrue(Path(source).is_file())

        args = parser.parse_args(["--train-config", "my_openpi_config"])
        self.assertEqual(resolve_spec_source(args), "my_openpi_config")
        with self.assertRaises(ValueError):
            resolve_spec_source(argparse.Namespace(policy_config="a.yaml", train_config="b"))


if __name__ == "__main__":
    unittest.main()
