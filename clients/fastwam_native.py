"""Native FastWAM client for a dual-Piper robot (msgpack WebSocket).

This talks to ``BdttK/FastWAM``'s ``scripts/fastwam_serve.py``.  It is a
*different protocol* from ``clients/fastwam.py`` (the competition
``POST /infer`` HTTP service): do not mix the two, and do not point this
client at an HTTP server (or an openpi server) by mistake.

Protocol (msgpack + numpy, default port 8001)::

    client -> server  {"type": "reset"}
    server -> client  {"ok": True}

    client -> server  {"type": "select_action",
                       "images": {"cam_high": uint8 (H, W, 3) RGB,
                                  "cam_left_wrist": uint8 (H, W, 3) RGB,
                                  "cam_right_wrist": uint8 (H, W, 3) RGB},
                       "state": float32 (32,),
                       "task": str}          # instruction text
    server -> client  {"action": float32 (32,)}  # ONE action step

The server is **stateful**: ``select_action`` computes a 32D action chunk
when its internal queue is empty (every ``--replan-steps`` calls, default 8)
and returns one step per call.  The client therefore calls it once per
control step, sequentially -- concurrent/streaming requests would interleave
and corrupt the server-side chunk.  Send ``reset`` before a rollout and after
an interrupted one to clear any pending actions.

Layouts (same dataset as ``pi05_piper``, "2 arms x 16"):

* state (32D): left[0:16] + right[16:32]; per arm
  ``joint(6), gripper(1), ee_pos(3), rot6d(6)``.
* action (32D): same per-arm layout; this client extracts the executable
  14D joint+gripper vector at ``[0:6, 6, 16:22, 22]`` (field "all" ->
  "joint_gripper" selection in :mod:`clients.slai_piper_policy`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client
from websockets.exceptions import ConnectionClosed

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
from .specs import slai_policy_spec_summary

#: ``scripts/fastwam_serve.py`` defaults (openpi/pi0.5 also commonly uses 8001;
#: check which service is actually listening before pointing this client at it).
FASTWAM_NATIVE_DEFAULT_HOST = "127.0.0.1"
FASTWAM_NATIVE_DEFAULT_PORT = 8001
FASTWAM_NATIVE_PROTOCOL = "fastwam_native_ws"
FASTWAM_NATIVE_DEFAULT_LABEL = "fastwam_native"

FASTWAM_NATIVE_IMAGE_IDS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
FASTWAM_NATIVE_STATE_DIM = 32
FASTWAM_NATIVE_RAW_ACTION_DIM = 32
FASTWAM_NATIVE_ACTION_DIM = 14

#: Default instruction for the CobotMagic items-handover task. The FastWAM
#: server wraps it as ``DEFAULT_PROMPT.format(task=...)`` and the text must
#: match the instruction used at training time.
FASTWAM_NATIVE_DEFAULT_INSTRUCTION = (
    "Pick up the pen, hand it over to the other arm and then place it in to the pen holder"
)


# ---------------------------------------------------------------------------
# msgpack-numpy codec (pip `msgpack-numpy`, NOT openpi's `__ndarray__` format)
# ---------------------------------------------------------------------------
#
# ``scripts/fastwam_serve.py`` imports the pip ``msgpack_numpy`` package and
# calls ``msgpack_numpy.patch()``.  That package encodes arrays as::
#
#     {b"nd": True, b"type": <dtype.str>, b"kind": <b""|b"V"|b"O">,
#      b"shape": <tuple>, b"data": <bytes>}
#
# whereas openpi's vendored ``clients/msgpack_numpy.py`` uses
# ``{b"__ndarray__": ...}``.  Sending the openpi layout leaves plain dicts on
# the server, and ``_resize_rgb`` then fails with
# ``TypeError: int() argument must be ... not 'dict'``.
# Decoding accepts both layouts so mixed revisions keep working.


def encode_ndarray(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "O":
            raise ValueError("Object arrays are not supported by the FastWAM native protocol")
        if obj.dtype.kind == "V":
            kind = b"V"
            type_spec = obj.dtype.descr
        else:
            kind = b""
            type_spec = obj.dtype.str
        return {
            b"nd": True,
            b"type": type_spec,
            b"kind": kind,
            b"shape": tuple(int(dim) for dim in obj.shape),
            b"data": obj.tobytes(),
        }
    if isinstance(obj, (np.bool_, np.number)):
        return {b"nd": False, b"type": obj.dtype.str, b"data": obj.tobytes()}
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


def decode_ndarray(obj: dict[Any, Any]) -> Any:
    if b"__ndarray__" in obj:  # tolerance for openpi-style servers/clients
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=tuple(obj[b"shape"]))
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    if b"nd" not in obj:
        return obj
    if obj[b"nd"] is True:
        kind = obj.get(b"kind", b"")
        if kind == b"V":
            descr = [tuple(t.decode() if isinstance(t, bytes) else t for t in d) for d in obj[b"type"]]
        elif kind == b"O":
            raise ValueError("Object arrays are not supported by the FastWAM native protocol")
        else:
            descr = obj[b"type"]
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(descr), shape=tuple(obj[b"shape"]))
    return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"type"]))[0]


def pack_message(message: dict[str, Any]) -> bytes:
    return msgpack.packb(message, default=encode_ndarray)


def unpack_message(raw: bytes | bytearray | memoryview) -> Any:
    return msgpack.unpackb(raw, object_hook=decode_ndarray)


@dataclass(frozen=True)
class FastWAMNativePolicySpec:
    train_config_name: str
    train_config: dict[str, Any]
    state_space: Any
    action_space: Any
    image_space: Any
    state_dim: int
    action_dim: int
    model_action_dim: int | None
    # One step per select_action; the 32-step chunk is entirely server-side.
    action_horizon: int
    default_chunk_size: int
    image_ids: tuple[str, ...]
    image_key_map: dict[str, str]
    instruction: str | None = None


def load_fastwam_native_policy_spec(
    train_config_name: str = FASTWAM_NATIVE_DEFAULT_LABEL,
    *,
    instruction: str | None = None,
) -> FastWAMNativePolicySpec:
    gripper = slai_piper_policy.GripperConfig(
        type="raw",
        threshold=0.01,
        full_width=slai_piper_policy.GRIPPER_FULL_WIDTH,
    )
    state_space = slai_piper_policy.StateSpaceConfig(
        ids="all",
        arms="dual",
        ee_rotation="rot6d",
        gripper=gripper,
    )
    action_space = slai_piper_policy.ActionSpaceConfig(
        ids="joint_gripper",
        arms="dual",
        ee_rotation="rot6d",
        gripper=gripper,
    )
    image_space = slai_piper_policy.ImageSpaceConfig(ids=list(FASTWAM_NATIVE_IMAGE_IDS))
    image_ids = tuple(slai_piper_policy.get_image_ids(image_space))
    return FastWAMNativePolicySpec(
        train_config_name=train_config_name,
        train_config={
            "server_protocol": FASTWAM_NATIVE_PROTOCOL,
            "raw_state_dim": FASTWAM_NATIVE_STATE_DIM,
            "raw_action_dim": FASTWAM_NATIVE_RAW_ACTION_DIM,
            "action_extraction": "joint_gripper @ [0:6, 6, 16:22, 22]",
        },
        state_space=state_space,
        action_space=action_space,
        image_space=image_space,
        state_dim=int(slai_piper_policy.get_space_dim(state_space)),
        action_dim=int(slai_piper_policy.get_space_dim(action_space)),
        model_action_dim=FASTWAM_NATIVE_RAW_ACTION_DIM,
        action_horizon=1,
        default_chunk_size=1,
        image_ids=image_ids,
        image_key_map={image_id: image_id for image_id in image_ids},
        instruction=instruction,
    )


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def build_native_state(
    snapshot: RobotSnapshot,
    spec: FastWAMNativePolicySpec,
    *,
    state_gripper_encoding: StateGripperEncoding = "policy",
) -> np.ndarray:
    state = build_full_piper_state(
        snapshot,
        spec,
        state_gripper_encoding=state_gripper_encoding,
    ).astype(np.float32)
    if state.shape != (FASTWAM_NATIVE_STATE_DIM,):
        raise ValueError(f"Native FastWAM state must be {FASTWAM_NATIVE_STATE_DIM}D, got {state.shape}")
    return state


def build_native_images(snapshot: RobotSnapshot, spec: FastWAMNativePolicySpec) -> dict[str, np.ndarray]:
    images: dict[str, np.ndarray] = {}
    for image_id in spec.image_ids:
        if image_id not in snapshot.images:
            raise KeyError(f"Snapshot is missing required image {image_id}")
        image = image_to_rgb(snapshot.images[image_id])
        images[image_id] = np.ascontiguousarray(image, dtype=np.uint8)
    return images


def build_select_action_message(
    snapshot: RobotSnapshot,
    *,
    instruction: str | None,
    spec: FastWAMNativePolicySpec,
    state_gripper_encoding: StateGripperEncoding = "policy",
    fps: float | None = None,
) -> dict[str, Any]:
    if instruction is None or not str(instruction).strip():
        raise ValueError("Native FastWAM select_action requires a non-empty instruction (`task`)")
    message: dict[str, Any] = {
        "type": "select_action",
        "images": build_native_images(snapshot, spec),
        "state": build_native_state(
            snapshot,
            spec,
            state_gripper_encoding=state_gripper_encoding,
        ),
        "task": str(instruction).strip(),
    }
    if fps is not None and float(fps) > 0.0:
        # Optional hint used by RTC servers to size the action prefix to the
        # measured inference latency. Older servers ignore unknown keys.
        message["fps"] = float(fps)
    return message


def extract_joint_gripper_action(
    raw_action: np.ndarray,
    spec: FastWAMNativePolicySpec,
) -> np.ndarray:
    """Extract the executable 14D joint+gripper vector from a 32D action."""
    action = np.asarray(raw_action, dtype=np.float64)
    if action.shape != (FASTWAM_NATIVE_RAW_ACTION_DIM,):
        raise ValueError(
            f"Native FastWAM action must be {FASTWAM_NATIVE_RAW_ACTION_DIM}D, got {action.shape}. "
            "A 14D reply means you are talking to the competition HTTP `/infer` protocol, not fastwam_serve.py."
        )
    action_space = slai_piper_policy.space_from_action_config(spec.action_space)
    joint_gripper = slai_piper_policy.extract_vec(action, action_space, spec.action_space.gripper)
    if joint_gripper.shape != (FASTWAM_NATIVE_ACTION_DIM,):
        raise ValueError(
            f"Extracted joint+gripper action must be {FASTWAM_NATIVE_ACTION_DIM}D, got {joint_gripper.shape}"
        )
    return joint_gripper


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class FastWAMNativePolicyClient:
    """msgpack WebSocket transport for ``scripts/fastwam_serve.py``."""

    def __init__(
        self,
        host: str = FASTWAM_NATIVE_DEFAULT_HOST,
        port: int = FASTWAM_NATIVE_DEFAULT_PORT,
        *,
        request_timeout_s: float = 120.0,
        connect_timeout_s: float = 15.0,
        connect_retry_s: float = 1.0,
    ) -> None:
        if request_timeout_s <= 0.0:
            raise ValueError("request_timeout_s must be positive")
        self.uri = host if str(host).startswith("ws") else f"ws://{host}:{int(port)}"
        self.request_timeout_s = float(request_timeout_s)
        self.connect_timeout_s = float(connect_timeout_s)
        self.connect_retry_s = max(0.05, float(connect_retry_s))
        self.websocket: websockets.sync.client.ClientConnection | None = None
        self.metadata: dict[str, Any] = {}
        self.server_rtc: bool | None = None
        self.websocket = self._open()
        try:
            self.reset()
        except Exception:
            self.close()
            raise
        self.metadata = {
            "server": "fastwam-native",
            "protocol": FASTWAM_NATIVE_PROTOCOL,
            "uri": self.uri,
            "rtc": bool(self.server_rtc),
        }

    # -- connection --------------------------------------------------------
    def _open(self) -> websockets.sync.client.ClientConnection:
        deadline = time.monotonic() + max(0.0, self.connect_timeout_s)
        last_exc: BaseException | None = None
        while True:
            remaining = deadline - time.monotonic()
            open_timeout = max(0.5, min(5.0, remaining if remaining > 0 else 0.5))
            try:
                return websockets.sync.client.connect(
                    self.uri,
                    compression=None,
                    max_size=None,
                    open_timeout=open_timeout,
                    proxy=None,
                )
            except (OSError, TimeoutError) as exc:
                last_exc = exc
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Native FastWAM server unreachable at {self.uri} "
                        f"after {self.connect_timeout_s:.1f}s: {exc!r}. "
                        "Check the server is running `scripts/fastwam_serve.py` and the port/tunnel."
                    ) from exc
                time.sleep(min(self.connect_retry_s, max(0.05, deadline - time.monotonic())))

    def close(self) -> None:
        websocket, self.websocket = self.websocket, None
        if websocket is not None:
            try:
                websocket.close()
            except Exception:
                pass

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(self.metadata)

    @property
    def closed(self) -> bool:
        return self.websocket is None

    # -- round trip --------------------------------------------------------
    def _roundtrip(self, message: dict[str, Any]) -> dict[str, Any]:
        websocket = self.websocket
        if websocket is None:
            raise RuntimeError("Native FastWAM connection is closed")
        try:
            websocket.send(pack_message(message))
            raw = websocket.recv(timeout=self.request_timeout_s)
        except TimeoutError as exc:
            raise RuntimeError(
                f"Native FastWAM server at {self.uri} did not reply to {message.get('type')!r} "
                f"within {self.request_timeout_s:.1f}s"
            ) from exc
        except (ConnectionClosed, OSError) as exc:
            self.websocket = None
            close = getattr(exc, "rcvd", None)
            code = getattr(close, "code", None) if close is not None else getattr(exc, "code", None)
            reason = getattr(close, "reason", None) if close is not None else getattr(exc, "reason", None)
            if code == 1011:
                raise RuntimeError(
                    f"Native FastWAM server at {self.uri} closed the connection with 1011 (internal error) "
                    f"while handling {message.get('type')!r}: the server handler raised. "
                    "Check the fastwam_serve.py console traceback on the GPU server. "
                    "KeyError 'images' usually means the server revision predates commit 92277d1 "
                    "(older protocol expects `input_image`); CUDA OOM means the GPU is too small or busy; "
                    "otherwise check that --ckpt/--stats/--task match the checkpoint."
                ) from exc
            detail = exc if code is None else f"close code={code} reason={reason!r}"
            raise RuntimeError(f"Native FastWAM connection to {self.uri} failed: {detail}") from exc

        if isinstance(raw, str):
            raise RuntimeError(
                f"Native FastWAM server at {self.uri} replied with text ({raw[:200]!r}); "
                "expected msgpack. This port is probably not scripts/fastwam_serve.py."
            )
        try:
            response = unpack_message(raw)
        except Exception as exc:
            raise RuntimeError(
                f"Native FastWAM server at {self.uri} sent a non-msgpack-numpy reply: {exc!r}"
            ) from exc
        if not isinstance(response, dict):
            raise RuntimeError(
                f"Native FastWAM server at {self.uri} replied with {type(response).__name__}, expected a dict"
            )
        if "error" in response:
            raise RuntimeError(f"Native FastWAM server error: {response['error']}")
        return response

    # -- protocol ----------------------------------------------------------
    def reset(self) -> dict[str, Any]:
        response = self._roundtrip({"type": "reset"})
        if not response.get("ok"):
            raise RuntimeError(
                f"Native FastWAM handshake at {self.uri} failed: reply to 'reset' was {sorted(response)}. "
                "This is not a BdttK/FastWAM fastwam_serve.py server (openpi sends server metadata "
                "on connect; the competition FastWAM service speaks HTTP /infer)."
            )
        self.server_rtc = bool(response.get("rtc", False))
        return {
            "ok": True,
            "protocol": FASTWAM_NATIVE_PROTOCOL,
            "uri": self.uri,
            "rtc": self.server_rtc,
        }

    def select_action(self, message: dict[str, Any]) -> np.ndarray:
        response = self._roundtrip(message)
        if "action" not in response:
            raise RuntimeError(
                f"Native FastWAM reply has no 'action' key (keys: {sorted(response)}). "
                "Check that the server is scripts/fastwam_serve.py."
            )
        action = np.asarray(response["action"], dtype=np.float32)
        if action.shape != (FASTWAM_NATIVE_RAW_ACTION_DIM,):
            raise RuntimeError(
                f"Native FastWAM 'action' must be {FASTWAM_NATIVE_RAW_ACTION_DIM}D, got {action.shape}. "
                "A (14,) reply is the competition HTTP `/infer` protocol; a (T, D) reply is an openpi chunk."
            )
        return action

    def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"action": self.select_action(payload)}


# ---------------------------------------------------------------------------
# Piper-facing client
# ---------------------------------------------------------------------------


class FastWAMNativePiperClient(SlaiPiperClient):
    def __init__(
        self,
        train_config_name: str = FASTWAM_NATIVE_DEFAULT_LABEL,
        *,
        host: str = FASTWAM_NATIVE_DEFAULT_HOST,
        port: int = FASTWAM_NATIVE_DEFAULT_PORT,
        request_timeout_s: float = 120.0,
        connect_timeout_s: float = 15.0,
        control_mode: ControlMode = "joints",
        joint_speed_percent: int = 50,
        ee_speed_percent: int = 50,
        gripper_effort: int | None = None,
        gripper_action_frames: int = 1,
        gripper_threshold: float | None = None,
        gripper_lower: float | None = None,
        gripper_upper: float | None = None,
        instruction: str | None = None,
        control_hz: float | None = None,
        state_gripper_encoding: StateGripperEncoding = "policy",
        action_gripper_encoding: ActionGripperEncoding = "policy",
    ) -> None:
        spec = load_fastwam_native_policy_spec(train_config_name, instruction=instruction)
        policy_client = FastWAMNativePolicyClient(
            host,
            port,
            request_timeout_s=request_timeout_s,
            connect_timeout_s=connect_timeout_s,
        )
        self.instruction = instruction
        self.control_hz = None if control_hz is None else float(control_hz)
        try:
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
                gripper_effort=gripper_effort,
                gripper_action_frames=gripper_action_frames,
            )
        except Exception:
            policy_client.close()
            raise

    def build_payload(
        self,
        snapshot: RobotSnapshot,
        prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        instruction = prompt if prompt is not None else self.instruction
        return build_select_action_message(
            snapshot,
            instruction=instruction,
            spec=self.spec,
            state_gripper_encoding=self.state_gripper_encoding,
            fps=self.control_hz,
        )

    def infer_actions(
        self,
        snapshot: RobotSnapshot,
        prompt: str | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """One ``select_action`` round trip -> one 14D joint+gripper action."""
        response = self.infer(snapshot, prompt=prompt, **kwargs)
        joint_gripper = extract_joint_gripper_action(np.asarray(response["action"]), self.spec)
        return joint_gripper.reshape(1, -1)

    def reset_session(self) -> dict[str, Any]:
        """Clear server-side pending actions (call before/after a rollout)."""
        return self.client.reset()

    def probe_server(self) -> dict[str, Any]:
        return self.client.reset()

    def close(self) -> None:
        self.client.close()

    def get_predicted_video(self, session_id: str) -> dict[str, Any]:
        raise RuntimeError(
            "Native FastWAM has no predicted-video WebSocket request; "
            "start the server with --visualize-future to dump imagined futures to disk instead."
        )

    def save_predicted_video(self, **kwargs: Any) -> None:
        del kwargs
        return None


def spec_summary(spec: FastWAMNativePolicySpec) -> dict[str, Any]:
    return slai_policy_spec_summary(
        spec,
        extra={
            "server_protocol": spec.train_config["server_protocol"],
            "raw_state_dim": spec.train_config["raw_state_dim"],
            "raw_action_dim": spec.train_config["raw_action_dim"],
            "action_extraction": spec.train_config["action_extraction"],
            "instruction": spec.instruction,
            "default_chunk_size": spec.default_chunk_size,
        },
    )
