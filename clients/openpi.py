"""OpenPI (pi0 / pi0.5 / pi0-fast) client for a dual-Piper robot.

This module is a standalone adaptation of the challenge deployment client.
Unlike the original version it does **not** require the ``openpi`` training
package to be installed on the robot-side machine: the state/action/image
spaces can be described by a small YAML/JSON policy spec instead.

Two ways to obtain a :class:`PiperPolicySpec`:

1. ``--policy-config configs/policies/pi05_piper.yaml`` (recommended)
   A local file describing the spaces used by your fine-tuned model.
2. ``--train-config <name>``
   Only works when the ``openpi`` package (with your training config) is
   importable in the current environment.  The spec is then derived from
   ``openpi.training.config.get_config(name).data`` exactly like the
   original challenge client.

The websocket protocol is byte-compatible with ``openpi``'s
``scripts/serve_policy.py``: first message is server metadata (msgpack), then
one ``infer`` request/response per action chunk.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import yaml

import numpy as np

from hardware.schemas import RobotSnapshot
from . import slai_piper_policy
from .base import (
    ActionGripperEncoding,
    ControlMode,
    SlaiPiperClient,
    StateGripperEncoding,
    build_full_piper_state,
    image_to_rgb,
)
from .specs import SlaiPolicySpec, slai_policy_spec_summary

PI05_DEFAULT_POLICY_CONFIG = "configs/policies/pi05_piper.yaml"


@dataclasses.dataclass(frozen=True)
class PiperPolicySpec(SlaiPolicySpec):
    """SLAI policy spec + optional prompt/image-key overrides."""

    prompt: str | None = None
    image_keys: dict[str, str] | None = None
    default_chunk_size: int | None = None
    # Image layout expected by the server's input transform:
    #   "chw" — openpi LeRobot Aloha/Piper configs (PiperInputs/AlohaInputs)
    #   "hwc" — SLAI/custom configs that expect channels-last
    image_layout: str = "hwc"
    # Payload key layout:
    #   "repacked" — {"state", "images", "prompt"}: what openpi's
    #                serve_policy.py + create_trained_policy actually expects
    #                (the config's repack transform is NOT applied at serving).
    #   "dataset"  — {"observation.state", "observation.images.*", "prompt"}:
    #                legacy challenge_deploy layout for servers that apply
    #                their own repack transform.
    payload_format: str = "repacked"


# ---------------------------------------------------------------------------
# Spec construction
# ---------------------------------------------------------------------------


def _gripper_config(value: Any) -> slai_piper_policy.GripperConfig | None:
    if value is None:
        return None
    if isinstance(value, slai_piper_policy.GripperConfig):
        return value
    if not isinstance(value, dict):
        raise TypeError(f"gripper spec must be a mapping or null, got {type(value).__name__}")
    return slai_piper_policy.GripperConfig(
        type=value.get("type", "raw"),
        threshold=float(value.get("threshold", 0.01)),
        full_width=float(value.get("full_width", slai_piper_policy.GRIPPER_FULL_WIDTH)),
    )


def _state_space_from_mapping(value: dict[str, Any] | None) -> slai_piper_policy.StateSpaceConfig:
    value = dict(value or {})
    return slai_piper_policy.StateSpaceConfig(
        ids=value.get("ids", "joints"),
        arms=value.get("arms", "dual"),
        ee_rotation=value.get("ee_rotation", "rot6d"),
        gripper=_gripper_config(value.get("gripper", {})),
    )


def _action_space_from_mapping(value: dict[str, Any] | None) -> slai_piper_policy.ActionSpaceConfig:
    value = dict(value or {})
    return slai_piper_policy.ActionSpaceConfig(
        ids=value.get("ids", "joints"),
        arms=value.get("arms", "dual"),
        ee_rotation=value.get("ee_rotation", "rot6d"),
        gripper=_gripper_config(value.get("gripper", {})),
    )


def _image_space_from_mapping(value: dict[str, Any] | str | list[str] | None) -> slai_piper_policy.ImageSpaceConfig:
    if isinstance(value, (str, list)):
        return slai_piper_policy.ImageSpaceConfig(ids=value)
    value = dict(value or {})
    return slai_piper_policy.ImageSpaceConfig(ids=value.get("ids", "all"))


def _image_layout(value: Any) -> str:
    layout = str(value or "hwc").strip().lower()
    if layout not in {"hwc", "chw"}:
        raise ValueError(f"image_layout must be 'hwc' or 'chw', got {value!r}")
    return layout


def _payload_format(value: Any) -> str:
    payload_format = str(value or "repacked").strip().lower()
    if payload_format not in {"repacked", "dataset"}:
        raise ValueError(f"payload_format must be 'repacked' or 'dataset', got {value!r}")
    return payload_format


def load_policy_spec_file(path: str | Path) -> PiperPolicySpec:
    spec_path = Path(path).expanduser()
    if not spec_path.exists():
        raise FileNotFoundError(f"Policy spec file not found: {spec_path}")
    if spec_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    elif spec_path.suffix.lower() == ".json":
        data = json.loads(spec_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported policy spec extension: {spec_path.suffix} (expected .yaml/.yml/.json)")
    if not isinstance(data, dict):
        raise ValueError(f"Policy spec root must be a mapping: {spec_path}")

    state_space = _state_space_from_mapping(data.get("state_space"))
    action_space = _action_space_from_mapping(data.get("action_space"))
    image_space = _image_space_from_mapping(data.get("image_space"))
    image_ids = tuple(slai_piper_policy.get_image_ids(image_space))

    image_keys = dict(slai_piper_policy.get_image_key_map(image_space))
    overrides = data.get("image_keys")
    if overrides:
        if not isinstance(overrides, dict):
            raise ValueError("image_keys must be a mapping of camera name -> observation key")
        unknown = sorted(set(overrides) - set(image_ids))
        if unknown:
            raise ValueError(f"image_keys refers to cameras not in image_space.ids: {unknown}")
        image_keys.update({str(key): str(value) for key, value in overrides.items()})

    model_action_dim = data.get("model_action_dim")
    action_horizon = data.get("action_horizon")
    return PiperPolicySpec(
        train_config_name=str(data.get("name") or spec_path.stem),
        train_config=dict(data),
        state_space=state_space,
        action_space=action_space,
        image_space=image_space,
        state_dim=int(slai_piper_policy.get_space_dim(state_space)),
        action_dim=int(slai_piper_policy.get_space_dim(action_space)),
        model_action_dim=None if model_action_dim is None else int(model_action_dim),
        action_horizon=None if action_horizon is None else int(action_horizon),
        image_ids=image_ids,
        image_key_map=image_keys,
        prompt=(str(data["default_prompt"]).strip() or None) if data.get("default_prompt") else None,
        image_keys=image_keys,
        default_chunk_size=(
            int(data["default_chunk_size"]) if data.get("default_chunk_size") is not None else None
        ),
        image_layout=_image_layout(data.get("image_layout")),
        payload_format=_payload_format(data.get("payload_format")),
    )


def _infer_image_layout_from_openpi_config(data_config: Any) -> str:
    """LeRobot Aloha/Piper input transforms expect CHW; custom SLAI configs use HWC."""
    transform_names = {
        type(transform).__name__ for transform in getattr(data_config.data_transforms, "inputs", ())
    }
    return "chw" if transform_names & {"PiperInputs", "AlohaInputs"} else "hwc"


def load_piper_policy_spec(source: str | Path = PI05_DEFAULT_POLICY_CONFIG) -> PiperPolicySpec:
    """Load a policy spec from a local YAML/JSON file or an openpi train-config name."""

    candidate = Path(str(source)).expanduser()
    if candidate.exists():
        return load_policy_spec_file(candidate)

    # Fall back to the openpi training config registry (original challenge behavior).
    try:
        from openpi.training import config as openpi_config
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise FileNotFoundError(
            f"Policy spec {source!r} is not a file and the openpi package is not installed. "
            "Pass --policy-config with a local YAML/JSON spec, or install openpi in this environment."
        ) from exc

    train_config = openpi_config.get_config(str(source))
    data_config = train_config.data
    missing = [name for name in ("state_space", "action_space", "image_space") if not hasattr(data_config, name)]
    if missing:
        raise TypeError(
            f"OpenPI train config {source!r} is not a SLAI Piper config; missing data fields: {missing}. "
            "Use --policy-config with a local spec instead."
        )
    return PiperPolicySpec(
        train_config_name=str(source),
        train_config=train_config,
        state_space=data_config.state_space,
        action_space=data_config.action_space,
        image_space=data_config.image_space,
        state_dim=int(slai_piper_policy.get_space_dim(data_config.state_space)),
        action_dim=int(slai_piper_policy.get_space_dim(data_config.action_space)),
        model_action_dim=getattr(train_config.model, "action_dim", None),
        action_horizon=getattr(train_config.model, "action_horizon", None),
        image_ids=tuple(slai_piper_policy.get_image_ids(data_config.image_space)),
        image_key_map=slai_piper_policy.get_image_key_map(data_config.image_space),
        prompt=None,
        image_keys=slai_piper_policy.get_image_key_map(data_config.image_space),
        default_chunk_size=None,
        image_layout=_infer_image_layout_from_openpi_config(data_config),
        payload_format="repacked",
    )


# ---------------------------------------------------------------------------
# Payload / client
# ---------------------------------------------------------------------------


def build_policy_payload(
    snapshot: RobotSnapshot,
    *,
    prompt: str | None,
    spec: PiperPolicySpec,
    state_gripper_encoding: StateGripperEncoding = "policy",
    rtc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if prompt is None:
        raise ValueError("OpenPI policy payload requires a prompt")
    state = build_full_piper_state(
        snapshot,
        spec,
        state_gripper_encoding=state_gripper_encoding,
    )
    images: dict[str, np.ndarray] = {}
    for image_id in spec.image_ids:
        if image_id not in snapshot.images:
            raise KeyError(f"Snapshot is missing required image {image_id}")
        image = image_to_rgb(snapshot.images[image_id])
        if getattr(spec, "image_layout", "hwc") == "chw":
            image = np.ascontiguousarray(np.transpose(image, (2, 0, 1)))
        images[image_id] = image

    if getattr(spec, "payload_format", "repacked") == "dataset":
        # Legacy challenge_deploy layout; only for servers that apply the
        # config's repack transform themselves.
        payload: dict[str, Any] = {"observation.state": state, "prompt": prompt}
        for image_id, dataset_key in spec.image_key_map.items():
            payload[dataset_key] = images[image_id]
        if rtc is not None:
            payload["rtc"] = rtc
        return payload

    # openpi serve_policy.py applies data_transforms directly; the config's
    # repack transform is NOT part of the serving pipeline.
    payload = {"state": state, "images": images, "prompt": prompt}
    if rtc is not None:
        # Real-Time Chunking request: actions the client will execute while this
        # inference is in flight; the server conditions the new chunk on them.
        payload["rtc"] = rtc
    return payload


class OpenPiPiperClient(SlaiPiperClient):
    def __init__(
        self,
        train_config_name: str | Path = PI05_DEFAULT_POLICY_CONFIG,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        control_mode: ControlMode = "joints",
        api_key: str | None = None,
        joint_speed_percent: int = 50,
        ee_speed_percent: int = 50,
        gripper_threshold: float | None = None,
        gripper_lower: float | None = None,
        gripper_upper: float | None = None,
        state_gripper_encoding: StateGripperEncoding = "policy",
        action_gripper_encoding: ActionGripperEncoding = "policy",
    ) -> None:
        from .websocket_client_policy import WebsocketClientPolicy

        spec = load_piper_policy_spec(train_config_name)
        policy_client = WebsocketClientPolicy(host, port, api_key=api_key)
        super().__init__(
            spec=spec,
            policy_client=policy_client,
            control_mode=control_mode,
            joint_speed_percent=joint_speed_percent,
            ee_speed_percent=ee_speed_percent,
            gripper_threshold=gripper_threshold,
            gripper_lower=gripper_lower,
            gripper_upper=gripper_upper,
            state_gripper_encoding=state_gripper_encoding,
            action_gripper_encoding=action_gripper_encoding,
        )

    def build_payload(self, snapshot: RobotSnapshot, prompt: str | None = None, **kwargs: Any) -> dict[str, Any]:
        rtc = kwargs.pop("rtc", None)
        del kwargs
        return build_policy_payload(
            snapshot,
            prompt=prompt,
            spec=self.spec,
            state_gripper_encoding=self.state_gripper_encoding,
            rtc=rtc,
        )


def spec_summary(spec: PiperPolicySpec) -> dict[str, Any]:
    return slai_policy_spec_summary(
        spec,
        extra={
            "prompt": getattr(spec, "prompt", None),
            "image_keys": getattr(spec, "image_keys", None),
            "image_layout": getattr(spec, "image_layout", None),
            "payload_format": getattr(spec, "payload_format", None),
            "default_chunk_size": getattr(spec, "default_chunk_size", None),
            "policy_config": (
                spec.train_config if isinstance(spec.train_config, dict) else None
            ),
        },
    )
