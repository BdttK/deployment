"""Deploy a fine-tuned FastWAM model on a dual-Piper robot (native protocol).

The policy server is ``BdttK/FastWAM``'s ``scripts/fastwam_serve.py``, a
*stateful* msgpack WebSocket service (default port 8001).  This script
captures the three cameras + 32D Piper state, calls ``select_action`` once per
control step, extracts the 14D joint+gripper action from the 32D reply, and
executes it on the Piper arms at 10 Hz.

Do **not** confuse this with ``run_fastwam_client.py``: that one speaks the
competition FastWAM HTTP ``POST /infer`` protocol (port 8765, 14D chunks).
Pointing either client at the other service fails fast with a protocol error.

Example::

    python run_fastwam_native_client.py \
        --host 127.0.0.1 --port 8001 \
        --instruction "Pick up the pen, hand it over to the other arm and then place it in to the pen holder" \
        --rollout-steps 600 --record
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from clients.fastwam_native import (
    FASTWAM_NATIVE_DEFAULT_INSTRUCTION,
    FASTWAM_NATIVE_DEFAULT_PORT,
    FastWAMNativePiperClient,
    load_fastwam_native_policy_spec,
    spec_summary,
)
from hardware.config import load_config
from rollout.execution import (
    RolloutMetrics,
    action_sequence,
    resolve_chunk_size,
    resolve_policy_steps,
    resolve_record_steps,
    run_chunk_sync_rollout,
    save_rollout_metrics,
)
from rollout.recording import (
    ExecutionRecordSink,
    RolloutVideoRecorder,
    save_frame1_image,
    save_recorded_actions,
)
from rollout.windowing import RuntimeExecutionWindow, preview_until_continue
from rollout.support import (
    add_gripper_encoding_args,
    apply_arm_gripper_overrides,
    apply_runtime_overrides,
    build_slai_recording_state,
    decoded_action_summary,
    ignore_recorder_signal_handlers,
    install_recorder_signal_handlers,
    make_dual_piper_runtime,
    make_slai_recording_schema,
    normalized_prompt,
    print_rollout_chunk_summary,
    record_name_prefix,
    resolve_dual_piper_init_joints,
)

DEPLOY_ROOT = Path(__file__).resolve().parent
#: Print one chunk summary every N control steps (one select_action == one step).
CHUNK_LOG_EVERY = 10


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Native FastWAM Piper client (msgpack WebSocket, scripts/fastwam_serve.py): "
            "stream cameras/state, receive one 32D action per step, command 14D joints."
        )
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=FASTWAM_NATIVE_DEFAULT_PORT)
    parser.add_argument("--request-timeout", type=float, default=120.0, help="Seconds to wait for one select_action reply.")
    parser.add_argument("--connect-timeout", type=float, default=15.0, help="Seconds to keep retrying the WebSocket connection.")
    parser.add_argument(
        "--instruction",
        "--prompt",
        dest="instruction",
        default=FASTWAM_NATIVE_DEFAULT_INSTRUCTION,
        help="Instruction text sent as the native protocol `task`; must match the training instruction.",
    )
    parser.add_argument("--control-mode", choices=["joints"], default="joints")
    parser.add_argument("--joint-speed-percent", type=int, default=50)
    parser.add_argument("--ee-speed-percent", type=int, default=50)
    parser.add_argument(
        "--gripper-effort",
        type=int,
        default=None,
        help="Piper SDK GripperCtrl effort in [0, 5000]. Defaults to the hardware layer value.",
    )
    parser.add_argument(
        "--gripper-action-frames",
        type=int,
        default=1,
        help=(
            "Only used when gripper commands are binarized. Open/close transitions are executed linearly "
            "across this many command frames while the other joints stay frozen."
        ),
    )
    parser.add_argument(
        "--gripper_threshold",
        type=float,
        default=None,
        help="Optional executable-scale gripper threshold in meters. Values below threshold close the gripper, and values above threshold command full open.",
    )
    for side in ("left", "right"):
        typo_aliases = [f"--{side}_gripper_thrshold"] if side == "left" else []
        parser.add_argument(
            f"--{side}_gripper_threshold",
            *typo_aliases,
            dest=f"{side}_gripper_threshold",
            type=float,
            default=None,
        )
        parser.add_argument(f"--{side}_gripper_lower", type=float, default=None)
        parser.add_argument(f"--{side}_gripper_upper", type=float, default=None)
    parser.add_argument("--gripper_lower", type=float, default=None)
    parser.add_argument("--gripper_upper", type=float, default=None)
    add_gripper_encoding_args(parser)
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=1000,
        help="Number of action frames to command; 0 means run until Ctrl-C.",
    )
    parser.add_argument(
        "--record-steps",
        type=int,
        default=None,
        help="Total frames to record; default is --rollout-steps. Requires --record or --window when set.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Action command frequency in Hz; matches the FastWAM dataset (10 Hz). 0 sends as fast as possible.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=["chunk_sync"],
        default="chunk_sync",
        help=(
            "The native server is stateful (one action per select_action, chunking inside the server), "
            "so only the blocking per-step loop is supported."
        ),
    )
    parser.add_argument("--metrics-json", default=None, help="Optional path to save rollout timing metrics as JSON.")
    parser.add_argument("--record", action="store_true", help="Record cameras, actions, and states into one deploy video.")
    parser.add_argument("--save-sep", action="store_true", help="Save one raw-camera video per recording camera; requires --record.")
    parser.add_argument("--record-dir", default=str(DEPLOY_ROOT / "artifacts" / "fastwam_native_records"))
    parser.add_argument("--config", default=str(DEPLOY_ROOT / "configs" / "dual_piper.yaml"))
    parser.add_argument("--left-can", default=None)
    parser.add_argument("--right-can", default=None)
    parser.add_argument(
        "--init-joints",
        nargs=14,
        type=float,
        default=None,
        help="Optional 14D dual-Piper initial qpos override: left 7 then right 7.",
    )
    parser.add_argument("--camera-high-serial", default=None)
    parser.add_argument("--camera-left-serial", default=None)
    parser.add_argument("--camera-right-serial", default=None)
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--window", nargs="?", const=1, type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Infer and decode the first action, but do not command Piper.")
    parser.add_argument("--spec-only", action="store_true", help="Only print the native FastWAM deploy spaces; no server or hardware.")
    parser.add_argument("--ready-timeout", type=float, default=15.0)
    return parser


def run_once(args: argparse.Namespace) -> None:
    if args.save_sep and not args.record:
        raise ValueError("--save-sep requires --record")
    if args.record_steps is not None and not (args.record or args.window):
        raise ValueError("--record-steps requires --record or --window")
    if args.request_timeout <= 0.0:
        raise ValueError("--request-timeout must be positive")
    if args.connect_timeout <= 0.0:
        raise ValueError("--connect-timeout must be positive")
    if args.gripper_effort is not None and not 0 <= args.gripper_effort <= 5000:
        raise ValueError("--gripper-effort must be in [0, 5000]")
    if args.gripper_action_frames <= 0:
        raise ValueError("--gripper-action-frames must be positive")
    if args.gripper_threshold is not None and args.gripper_threshold < 0.0:
        raise ValueError("--gripper_threshold must be non-negative")
    if args.gripper_threshold is not None and (args.gripper_lower is not None or args.gripper_upper is not None):
        raise ValueError("--gripper_threshold cannot be combined with --gripper_lower/--gripper_upper")

    instruction = normalized_prompt(args.instruction)
    if instruction is None:
        raise RuntimeError("Native FastWAM requires --instruction (the training instruction text).")
    spec = load_fastwam_native_policy_spec(instruction=instruction)
    print(json.dumps(spec_summary(spec), indent=2), flush=True)
    if args.spec_only:
        return
    if args.rollout_steps < 0:
        raise ValueError("--rollout-steps must be non-negative")
    record_steps = resolve_record_steps(args.rollout_steps, args.record_steps)
    policy_steps = resolve_policy_steps(args.rollout_steps, record_steps)
    if args.fps < 0.0:
        raise ValueError("--fps must be non-negative")

    # Connects, then round-trips `reset` to prove this is fastwam_serve.py.
    client = FastWAMNativePiperClient(
        host=args.host,
        port=args.port,
        request_timeout_s=args.request_timeout,
        connect_timeout_s=args.connect_timeout,
        control_mode=args.control_mode,
        joint_speed_percent=args.joint_speed_percent,
        ee_speed_percent=args.ee_speed_percent,
        gripper_effort=args.gripper_effort,
        gripper_action_frames=args.gripper_action_frames,
        gripper_threshold=args.gripper_threshold,
        gripper_lower=args.gripper_lower,
        gripper_upper=args.gripper_upper,
        instruction=instruction,
        control_hz=args.fps,
        state_gripper_encoding=args.state_gripper,
        action_gripper_encoding=args.action_gripper,
    )
    apply_arm_gripper_overrides(client, args)
    state_builder = lambda snapshot, policy_spec: build_slai_recording_state(
        snapshot,
        policy_spec,
        state_gripper_encoding=args.state_gripper,
    )
    server_metadata = client.get_server_metadata()
    print(json.dumps({"server_metadata": server_metadata}, indent=2), flush=True)
    print(json.dumps({"prompt": {"value": instruction, "source": "cli", "protocol_field": "task"}}, indent=2), flush=True)
    print(json.dumps({"server_preflight": client.probe_server()}, indent=2), flush=True)

    runtime_config = apply_runtime_overrides(load_config(args.config), args)
    robot, cameras, source = make_dual_piper_runtime(
        runtime_config,
        commands_enabled=not args.dry_run,
        name="fastwam_native_piper_client",
    )
    recording_schema = make_slai_recording_schema(spec, args.control_mode)
    runtime_window = (
        RuntimeExecutionWindow(schema=recording_schema, display_index=args.window)
        if args.window
        else None
    )
    saved_actions: list[np.ndarray] | None = [] if args.record else None
    recorder = (
        RolloutVideoRecorder(
            output_dir=args.record_dir,
            schema=recording_schema,
            fps=args.fps,
            name_prefix=record_name_prefix(args, server_metadata, label="fastwam_native"),
            save_separate_videos=args.save_sep,
            **RolloutVideoRecorder.video_plot_kwargs(args),
        )
        if args.record
        else None
    )
    record_sink = (
        ExecutionRecordSink(recorder=recorder, runtime_window=runtime_window)
        if recorder is not None or runtime_window is not None
        else None
    )
    install_recorder_signal_handlers(recorder)

    first_obs_snapshot = None
    frame1_path = None
    metrics = None
    rollout_error: BaseException | None = None
    robot.connect(read_only=args.dry_run)
    try:
        if cameras is not None:
            cameras.start()
        if not source.wait_until_ready(timeout_s=args.ready_timeout):
            raise RuntimeError("Timed out waiting for Piper/RealSense data")

        if args.dry_run:
            snapshot = source.capture_snapshot()
            first_obs_snapshot = snapshot
            try:
                actions = action_sequence(client.infer_actions(snapshot, prompt=instruction))
            except RuntimeError as exc:
                print(json.dumps({"infer_error": str(exc)}, indent=2), flush=True)
                raise SystemExit(1) from exc
            if record_sink is not None:
                record_sink.record(
                    images=snapshot.images,
                    action=actions[0],
                    state=state_builder(snapshot, spec),
                    timestamp_s=snapshot.timestamp_s,
                )
            if saved_actions is not None:
                saved_actions.append(actions[0].copy())
            if recorder is not None:
                frame1_path = save_frame1_image(recorder, snapshot, preferred_names=tuple(spec.image_ids))
                if frame1_path is not None:
                    print(f"Frame1 image saved to {frame1_path}", flush=True)
            if args.window:
                preview_until_continue(source)
            print(json.dumps({"first_action_14d": np.round(actions[0], 6).tolist()}, indent=2), flush=True)
            print(json.dumps(decoded_action_summary(client.decode_action(actions[0])), indent=2), flush=True)
            return

        print('{"hardware_init": "enable_dual_piper"}', flush=True)
        if not robot.enable():
            print("Warning: Piper arm enable check did not report success; continuing anyway.", flush=True)

        initial_joints = resolve_dual_piper_init_joints(args.init_joints)
        print(json.dumps({"initial_pose": {"qpos": initial_joints.tolist()}}, indent=2), flush=True)
        robot.move_to_joint_positions(
            initial_joints,
            speed_percent=args.joint_speed_percent,
            gripper_effort=args.gripper_effort,
        )
        first_obs_snapshot = source.capture_snapshot()
        if recorder is not None:
            frame1_path = save_frame1_image(recorder, first_obs_snapshot, preferred_names=tuple(spec.image_ids))
            if frame1_path is not None:
                print(f"Frame1 image saved to {frame1_path}", flush=True)
        if args.window:
            preview_until_continue(source)
        chunk_size = resolve_chunk_size(spec, None)

        print(
            json.dumps(
                {
                    "rollout": {
                        "server_protocol": "fastwam_native_ws",
                        "execution_mode": args.execution_mode,
                        "rollout_steps": args.rollout_steps,
                        "record_steps": record_steps,
                        "chunk_size": chunk_size,
                        "fps": args.fps,
                        "joint_speed_percent": args.joint_speed_percent,
                        "gripper_effort": args.gripper_effort,
                        "gripper_action_frames": args.gripper_action_frames,
                        "gripper_threshold": args.gripper_threshold,
                        "gripper_lower": args.gripper_lower,
                        "gripper_upper": args.gripper_upper,
                        "state_gripper": args.state_gripper,
                        "action_gripper": args.action_gripper,
                    }
                },
                indent=2,
            ),
            flush=True,
        )

        def log_chunk(chunk_index: int, action_count: int, executed_steps: int, first_action: np.ndarray) -> None:
            if chunk_index % CHUNK_LOG_EVERY != 0:
                return
            print_rollout_chunk_summary(
                client=client,
                chunk_index=chunk_index,
                action_count=action_count,
                executed_steps=executed_steps,
                rollout_steps=policy_steps,
                first_action=first_action,
            )

        try:
            metrics = run_chunk_sync_rollout(
                client=client,
                source=source,
                robot=robot,
                spec=spec,
                prompt=instruction,
                rollout_steps=args.rollout_steps,
                record_steps=record_steps,
                chunk_size=chunk_size,
                fps=args.fps,
                recorder=record_sink,
                saved_actions=saved_actions,
                log_chunk=log_chunk,
                initial_snapshot=first_obs_snapshot,
                state_builder=state_builder,
            )
        except RuntimeError as exc:
            # Server-side failure / dropped connection: stop commanding and keep
            # the recording + metrics instead of dying with a raw traceback.
            rollout_error = exc
            print(json.dumps({"rollout_error": str(exc)}, indent=2), flush=True)
            metrics = RolloutMetrics(execution_mode="chunk_sync")
            metrics.stop_reason = f"rollout_error: {exc}"
        if metrics.interrupted:
            print("Interrupted by user; stopping rollout.", flush=True)
        metrics_summary, written_metric_paths = save_rollout_metrics(
            metrics,
            metrics_json_path=args.metrics_json,
            run_dir=recorder.run_dir if recorder is not None else None,
            record_stem=recorder.record_stem if recorder is not None else None,
        )
        print(json.dumps({"rollout_metrics": metrics_summary}, indent=2), flush=True)
        for metrics_path in written_metric_paths:
            print(f"Rollout metrics saved to {metrics_path}", flush=True)
    except KeyboardInterrupt:
        print("Interrupted by user; stopping rollout.", flush=True)
    finally:
        ignore_recorder_signal_handlers(recorder)
        # Clear any unconsumed actions from the server-side chunk.
        if getattr(client.client, "closed", False):
            print("FastWAM connection already closed; skipping server reset.", flush=True)
        else:
            try:
                client.reset_session()
            except Exception as exc:
                print(f"Failed to reset FastWAM server session: {exc}", flush=True)
        try:
            client.close()
        except Exception as exc:
            print(f"Failed to close FastWAM connection cleanly: {exc}", flush=True)
        if cameras is not None:
            try:
                cameras.stop()
            except Exception as exc:
                print(f"Failed to stop cameras cleanly: {exc}", flush=True)
        try:
            robot.disconnect()
        except Exception as exc:
            print(f"Failed to disconnect robot cleanly: {exc}", flush=True)
        if recorder is not None:
            try:
                action_path = save_recorded_actions(recorder, saved_actions, recording_schema.action_names)
                print(f"Action/state saved to {action_path}", flush=True)
            except Exception as exc:
                print(f"Failed to save actions: {exc}", flush=True)
            output_path = None
            try:
                output_path = recorder.finalize()
            except Exception as exc:
                print(f"Failed to finalize recording: {exc}", flush=True)
            if output_path is not None:
                print(f"Recording saved to {output_path}", flush=True)
                for separate_video_path in recorder.separate_video_paths:
                    print(f"Separate camera video saved to {separate_video_path}", flush=True)
                try:
                    if frame1_path is None:
                        frame1_path = save_frame1_image(
                            recorder,
                            first_obs_snapshot,
                            preferred_names=tuple(spec.image_ids),
                        )
                    if frame1_path is not None:
                        print(f"Frame1 image saved to {frame1_path}", flush=True)
                except Exception as exc:
                    print(f"Failed to save frame1 image: {exc}", flush=True)
        if runtime_window is not None:
            runtime_window.close()
    if rollout_error is not None:
        raise SystemExit(1)


def main() -> None:
    run_once(build_parser().parse_args())


if __name__ == "__main__":
    main()
