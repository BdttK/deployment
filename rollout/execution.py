from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import threading
import time
from typing import Any, Callable, Literal

import numpy as np

from hardware.schemas import RobotSnapshot
from .buffer import StreamActionBuffer
from .metrics import save_rollout_metrics_summary


ExecutionMode = Literal["streaming", "chunk_sync"]
ChunkLogger = Callable[[int, int, int, np.ndarray], None]
ConfiguredStateBuilder = Callable[[Any, Any], np.ndarray]


@dataclass
class RolloutMetrics:
    execution_mode: ExecutionMode
    executed_steps: int = 0
    inferred_chunks: int = 0
    empty_action_polls: int = 0
    inference_errors: int = 0
    last_inference_error: str | None = None
    inference_seconds: list[float] = field(default_factory=list)
    command_period_seconds: list[float] = field(default_factory=list)
    command_seconds: list[float] = field(default_factory=list)
    rollout_started_at_s: float = field(default_factory=time.monotonic)
    interrupted: bool = False
    stop_reason: str | None = None
    rtc_enabled: bool = False
    rtc_chunks: int = 0
    rtc_prefix_steps: list[int] = field(default_factory=list)
    rtc_underrun_steps: int = 0

    def record_inference(self, seconds: float) -> None:
        self.inferred_chunks += 1
        self.inference_seconds.append(float(seconds))

    def record_inference_error(self, exc: BaseException) -> None:
        self.inference_errors += 1
        self.last_inference_error = repr(exc)

    def record_command(self, *, period_seconds: float | None, command_seconds: float) -> None:
        self.executed_steps += 1
        if period_seconds is not None:
            self.command_period_seconds.append(float(period_seconds))
        self.command_seconds.append(float(command_seconds))

    def mark_interrupted(self, reason: str | None = None) -> None:
        self.interrupted = True
        self.stop_reason = reason or "KeyboardInterrupt"

    @staticmethod
    def stats(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "p50": None, "p95": None, "max": None}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "executed_steps": self.executed_steps,
            "inferred_chunks": self.inferred_chunks,
            "empty_action_polls": self.empty_action_polls,
            "inference_errors": self.inference_errors,
            "last_inference_error": self.last_inference_error,
            "rollout_wall_seconds": float(time.monotonic() - self.rollout_started_at_s),
            "inference_seconds": self.stats(self.inference_seconds),
            "command_period_seconds": self.stats(self.command_period_seconds),
            "command_seconds": self.stats(self.command_seconds),
            "interrupted": self.interrupted,
            "stop_reason": self.stop_reason,
            "rtc": {
                "enabled": self.rtc_enabled,
                "chunks": self.rtc_chunks,
                "prefix_steps": self.stats([float(v) for v in self.rtc_prefix_steps]),
                "underrun_steps": self.rtc_underrun_steps,
            },
        }


def save_rollout_metrics(
    metrics: RolloutMetrics,
    *,
    metrics_json_path: str | Path | None = None,
    run_dir: Path | None = None,
    record_stem: str | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    metrics_summary = metrics.summary()
    written_paths = save_rollout_metrics_summary(
        metrics_summary,
        metrics_json_path=metrics_json_path,
        run_dir=run_dir,
        record_stem=record_stem,
    )
    return metrics_summary, written_paths


def action_sequence(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim == 1:
        return actions.reshape(1, -1)
    if actions.ndim == 2:
        return actions
    raise ValueError(f"Expected action vector or action chunk, got shape {actions.shape}")


def resolve_chunk_size(spec: Any, requested_chunk_size: int | None) -> int | None:
    if requested_chunk_size is not None:
        if requested_chunk_size <= 0:
            raise ValueError("--chunk-size must be positive when provided")
        return requested_chunk_size
    default_chunk_size = getattr(spec, "default_chunk_size", None)
    if default_chunk_size is not None and int(default_chunk_size) > 0:
        return int(default_chunk_size)
    if spec.action_horizon is not None and spec.action_horizon > 0:
        return int(spec.action_horizon)
    return None


def trim_chunk(actions: np.ndarray, chunk_size: int | None) -> np.ndarray:
    actions = action_sequence(actions)
    if chunk_size is None:
        return actions
    return actions[: min(chunk_size, len(actions))]


def resolve_record_steps(rollout_steps: int, record_steps: int | None) -> int:
    if record_steps is None:
        return rollout_steps
    if record_steps < 0:
        raise ValueError("--record-steps must be non-negative")
    return int(record_steps)


def resolve_policy_steps(rollout_steps: int, record_steps: int) -> int:
    if record_steps > 0 and (rollout_steps == 0 or record_steps < rollout_steps):
        return record_steps
    return rollout_steps


def sleep_until_next_action(action_start_s: float, fps: float) -> None:
    if fps <= 0.0:
        return
    action_period_s = 1.0 / fps
    elapsed_s = time.monotonic() - action_start_s
    remaining_s = action_period_s - elapsed_s
    if remaining_s > 0.0:
        time.sleep(remaining_s)


def configured_state_after_command(
    robot: Any,
    spec: Any,
    state_builder: ConfiguredStateBuilder | None,
) -> np.ndarray:
    if state_builder is None:
        raise ValueError("A state_builder is required when recording rollout state")
    snapshot = RobotSnapshot(timestamp_s=time.time(), state=robot.read_state(), images={})
    return state_builder(snapshot, spec)


def record_no_action_frames(
    *,
    source: Any,
    robot: Any,
    spec: Any,
    fps: float,
    recorder: Any | None,
    record_steps: int,
    recorded_steps: int,
    state_builder: ConfiguredStateBuilder | None,
    capture_snapshot: Callable[[], Any] | None = None,
) -> None:
    if recorder is None:
        return
    no_action = np.full(int(spec.action_dim), np.nan, dtype=np.float64)
    while record_steps == 0 or recorded_steps < record_steps:
        step_start_s = time.monotonic()
        snapshot = capture_snapshot() if capture_snapshot is not None else source.capture_snapshot()
        recorder.record(
            images=snapshot.images,
            action=no_action,
            state=configured_state_after_command(robot, spec, state_builder),
            timestamp_s=time.time(),
        )
        recorded_steps += 1
        sleep_until_next_action(step_start_s, fps)


def run_chunk_sync_rollout(
    *,
    client: Any,
    source: Any,
    robot: Any,
    spec: Any,
    prompt: str,
    rollout_steps: int,
    chunk_size: int | None,
    fps: float,
    record_steps: int | None = None,
    recorder: Any | None = None,
    saved_actions: list[np.ndarray] | None = None,
    log_chunk: ChunkLogger | None = None,
    initial_snapshot: Any | None = None,
    state_builder: ConfiguredStateBuilder | None = None,
    run_control: Any | None = None,
    on_step: Callable[[int], None] | None = None,
) -> RolloutMetrics:
    metrics = RolloutMetrics(execution_mode="chunk_sync")
    total_record_steps = resolve_record_steps(rollout_steps, record_steps)
    policy_steps = resolve_policy_steps(rollout_steps, total_record_steps)
    chunk_index = 0
    last_command_start_s: float | None = None
    next_snapshot = initial_snapshot
    wait_for_feedback_slot = getattr(client, "wait_for_feedback_slot", None)

    try:
        while policy_steps == 0 or metrics.executed_steps < policy_steps:
            if run_control is not None:
                run_control.check()
            inference_start_s = time.monotonic()
            chunk_snapshot = next_snapshot if next_snapshot is not None else source.capture_snapshot()
            next_snapshot = None
            actions = trim_chunk(client.infer_actions(chunk_snapshot, prompt=prompt), chunk_size)
            metrics.record_inference(time.monotonic() - inference_start_s)

            requested_actions = len(actions)
            if policy_steps > 0:
                requested_actions = min(requested_actions, policy_steps - metrics.executed_steps)
            if requested_actions <= 0:
                break

            if log_chunk is not None:
                log_chunk(chunk_index, requested_actions, metrics.executed_steps, actions[0])

            for action_index, action in enumerate(actions[:requested_actions]):
                if wait_for_feedback_slot is not None:
                    wait_for_feedback_slot()
                action_start_s = time.monotonic()
                period_seconds = None if last_command_start_s is None else action_start_s - last_command_start_s
                last_command_start_s = action_start_s
                frame_snapshot = chunk_snapshot if action_index == 0 else source.capture_snapshot()
                command_start_s = time.monotonic()
                if run_control is None:
                    client.command_action(robot, action)
                else:
                    run_control.command(client.command_action, robot, action)
                command_return_s = time.monotonic()
                if on_step is not None:
                    on_step(metrics.executed_steps + 1)
                if saved_actions is not None:
                    saved_actions.append(np.asarray(action, dtype=np.float64).copy())
                if recorder is not None:
                    recorder.record(
                        images=frame_snapshot.images,
                        action=action,
                        state=configured_state_after_command(robot, spec, state_builder),
                        timestamp_s=time.time(),
                    )
                metrics.record_command(
                    period_seconds=period_seconds,
                    command_seconds=time.monotonic() - command_start_s,
                )
                after_action = getattr(client, "after_action", None)
                if after_action is not None:
                    # Chunk policies may need every real post-command observation
                    # for history. Upload is asynchronous, not a per-step infer RPC.
                    # Use this dispatch as the clock. A delayed frame or read
                    # must not cause a burst of catch-up commands.
                    sleep_until_next_action(command_return_s, fps)
                    if run_control is not None:
                        run_control.check()
                    after_action(source.capture_snapshot())
                if policy_steps > 0 and metrics.executed_steps >= policy_steps:
                    break
                if after_action is None:
                    sleep_until_next_action(action_start_s, fps)
            chunk_index += 1
    except KeyboardInterrupt as exc:
        metrics.mark_interrupted(repr(exc))
    except Exception as exc:
        if run_control is None or not run_control.is_operator_stop(exc):
            raise
        metrics.mark_interrupted("operator_stop")
    if not metrics.interrupted:
        try:
            record_no_action_frames(
                source=source,
                robot=robot,
                spec=spec,
                fps=fps,
                recorder=recorder,
                record_steps=total_record_steps,
                recorded_steps=metrics.executed_steps,
                state_builder=state_builder,
            )
        except KeyboardInterrupt as exc:
            metrics.mark_interrupted(repr(exc))

    return metrics


def run_temporal_smoothing_rollout(
    *,
    client: Any,
    source: Any,
    robot: Any,
    spec: Any,
    prompt: str,
    rollout_steps: int,
    chunk_size: int | None,
    fps: float,
    inference_rate: float,
    latency_k: int,
    min_smooth_steps: int,
    buffer_max_chunks: int,
    rtc_enabled: bool = False,
    rtc_guidance_weight: float = 0.5,
    rtc_margin_steps: int = 1,
    rtc_blend_steps: int = 2,
    rtc_initial_infer_seconds: float = 0.3,
    record_steps: int | None = None,
    recorder: Any | None = None,
    saved_actions: list[np.ndarray] | None = None,
    log_chunk: ChunkLogger | None = None,
    first_action_timeout_s: float = 15.0,
    initial_snapshot: Any | None = None,
    state_builder: ConfiguredStateBuilder | None = None,
) -> RolloutMetrics:
    metrics = RolloutMetrics(execution_mode="streaming", rtc_enabled=bool(rtc_enabled))
    total_record_steps = resolve_record_steps(rollout_steps, record_steps)
    policy_steps = resolve_policy_steps(rollout_steps, total_record_steps)
    buffer = StreamActionBuffer(
        max_chunks=buffer_max_chunks,
        state_dim=spec.action_dim,
        smooth_method="temporal",
    )
    capture_lock = threading.Lock()
    stop_event = threading.Event()

    def capture_snapshot() -> Any:
        with capture_lock:
            return source.capture_snapshot()

    def expected_delay_steps() -> int:
        """Actions expected to be executed while one inference is in flight."""
        if fps <= 0.0:
            return 1
        recent = metrics.inference_seconds[-5:]
        estimate_s = float(np.median(np.asarray(recent, dtype=np.float64))) if recent else rtc_initial_infer_seconds
        return max(1, int(math.ceil(estimate_s * fps)) + max(0, int(rtc_margin_steps)))

    def infer_from_snapshot(snapshot: Any, chunk_index: int) -> int:
        inference_start_s = time.monotonic()
        request_step = metrics.executed_steps
        rtc_payload: dict[str, Any] | None = None
        prefix_steps = 0
        if rtc_enabled:
            # RTC prefix = the actions the executor will consume during this request.
            # The server conditions the new chunk on them, so when it arrives the
            # executor can continue at the same point in the plan without a jump.
            prefix = buffer.peek_actions(expected_delay_steps(), pad_last=True)
            if prefix is not None and len(prefix) > 0:
                prefix_steps = len(prefix)
                rtc_payload = {
                    "action_prefix": np.asarray(prefix, dtype=np.float32),
                    "prefix_len": prefix_steps,
                    "guidance_weight": float(rtc_guidance_weight),
                }
        actions = trim_chunk(
            client.infer_actions(snapshot, prompt=prompt, rtc=rtc_payload), chunk_size
        )
        if len(actions) > 0:
            if rtc_enabled:
                consumed_steps = max(0, int(metrics.executed_steps) - request_step)
                # If the real delay overran the conditioned prefix, crossfade from the
                # last executed action; otherwise the new chunk already matches it.
                blend_steps = rtc_blend_steps if consumed_steps > prefix_steps else 0
                inserted = buffer.integrate_rtc_chunk(
                    actions, consumed_steps, blend_steps=blend_steps
                )
                if inserted:
                    metrics.rtc_chunks += 1
                    metrics.rtc_prefix_steps.append(prefix_steps)
            else:
                buffer.integrate_new_chunk(actions, max_k=latency_k, min_m=min_smooth_steps)
            metrics.record_inference(time.monotonic() - inference_start_s)
            if log_chunk is not None:
                log_chunk(chunk_index, len(actions), metrics.executed_steps, actions[0])
            return chunk_index + 1
        return chunk_index

    initial_chunk_index = 0
    if initial_snapshot is not None:
        try:
            initial_chunk_index = infer_from_snapshot(initial_snapshot, initial_chunk_index)
        except Exception as exc:
            metrics.record_inference_error(exc)

    def inference_loop(chunk_index_start: int) -> None:
        chunk_index = chunk_index_start
        period_s = 1.0 / inference_rate if inference_rate > 0.0 else 0.0
        while not stop_event.is_set():
            try:
                snapshot = capture_snapshot()
                loop_start_s = time.monotonic()
                chunk_index = infer_from_snapshot(snapshot, chunk_index)
            except Exception as exc:
                metrics.record_inference_error(exc)
                loop_start_s = time.monotonic()

            elapsed_s = time.monotonic() - loop_start_s
            sleep_s = max(0.0, period_s - elapsed_s)
            if sleep_s > 0.0:
                stop_event.wait(sleep_s)

    inference_thread = threading.Thread(target=inference_loop, args=(initial_chunk_index,), daemon=True)
    inference_thread.start()
    wait_start_s = time.monotonic()
    last_command_start_s: float | None = None

    try:
        while policy_steps == 0 or metrics.executed_steps < policy_steps:
            action_start_s = time.monotonic()
            action = buffer.pop_next_action()
            if action is None:
                metrics.empty_action_polls += 1
                if rtc_enabled and metrics.executed_steps > 0:
                    # The queue ran dry before the next chunk arrived; this is the
                    # only remaining source of a visible stall under RTC.
                    metrics.rtc_underrun_steps += 1
                if (
                    metrics.executed_steps == 0
                    and time.monotonic() - wait_start_s > first_action_timeout_s
                    and metrics.inference_errors > 0
                ):
                    raise RuntimeError(
                        "Timed out waiting for the first smoothed action; "
                        f"last inference error: {metrics.last_inference_error}"
                    )
                time.sleep(0.001 if fps <= 0.0 else min(0.001, 1.0 / fps))
                continue

            period_seconds = None if last_command_start_s is None else action_start_s - last_command_start_s
            last_command_start_s = action_start_s
            frame_snapshot = capture_snapshot()
            command_start_s = time.monotonic()
            client.command_action(robot, action)
            if saved_actions is not None:
                saved_actions.append(np.asarray(action, dtype=np.float64).copy())
            if recorder is not None:
                recorder.record(
                    images=frame_snapshot.images,
                    action=action,
                    state=configured_state_after_command(robot, spec, state_builder),
                    timestamp_s=time.time(),
                )
            metrics.record_command(
                period_seconds=period_seconds,
                command_seconds=time.monotonic() - command_start_s,
            )
            if policy_steps > 0 and metrics.executed_steps >= policy_steps:
                break
            sleep_until_next_action(action_start_s, fps)
    except KeyboardInterrupt as exc:
        metrics.mark_interrupted(repr(exc))
    finally:
        stop_event.set()
        inference_thread.join(timeout=1.0)
    if not metrics.interrupted:
        try:
            record_no_action_frames(
                source=source,
                robot=robot,
                spec=spec,
                fps=fps,
                recorder=recorder,
                record_steps=total_record_steps,
                recorded_steps=metrics.executed_steps,
                state_builder=state_builder,
                capture_snapshot=capture_snapshot,
            )
        except KeyboardInterrupt as exc:
            metrics.mark_interrupted(repr(exc))

    return metrics
