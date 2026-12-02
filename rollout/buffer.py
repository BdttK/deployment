from __future__ import annotations

from collections import deque
import threading

import numpy as np


class StreamActionBuffer:
    """Action chunk buffer for temporal smoothing."""

    def __init__(
        self,
        max_chunks: int = 10,
        decay_alpha: float = 0.25,
        state_dim: int = 14,
        smooth_method: str = "temporal",
    ) -> None:
        self.chunks = deque()
        self.max_chunks = max_chunks
        self.lock = threading.Lock()
        self.decay_alpha = float(decay_alpha)
        self.state_dim = state_dim
        self.smooth_method = smooth_method
        self.cur_chunk = deque()
        self.k = 0
        self.last_action: np.ndarray | None = None

    def integrate_new_chunk(self, actions_chunk: np.ndarray, max_k: int, min_m: int = 8) -> None:
        with self.lock:
            if actions_chunk is None or len(actions_chunk) == 0:
                return
            max_k = max(0, int(max_k))
            min_m = max(1, int(min_m))
            drop_n = min(self.k, max_k)
            if drop_n >= len(actions_chunk):
                return
            new_chunk = [a.copy() for a in actions_chunk[drop_n:]]
            if len(self.cur_chunk) == 0 and self.last_action is not None:
                old_list = [np.asarray(self.last_action, dtype=float).copy() for _ in range(min_m)]
                self.last_action = None
            else:
                old_list = list(self.cur_chunk)
                if len(old_list) > 0 and len(old_list) < min_m:
                    tail = np.asarray(old_list[-1], dtype=float).copy()
                    old_list.extend([tail.copy() for _ in range(min_m - len(old_list))])
                elif len(old_list) == 0:
                    self.cur_chunk = deque(new_chunk, maxlen=None)
                    self.k = 0
                    return

            new_list = list(new_chunk)
            overlap_len = min(len(old_list), len(new_list))
            if overlap_len <= 0:
                self.cur_chunk = deque(new_list, maxlen=None)
                self.k = 0
                return

            if len(old_list) > len(new_list):
                old_list = old_list[: len(new_list)]
                overlap_len = len(new_list)

            if overlap_len == 1:
                w_old = np.array([1.0], dtype=float)
            else:
                w_old = np.linspace(1.0, 0.0, overlap_len, dtype=float)
            w_new = 1.0 - w_old

            smoothed = [
                (w_old[i] * np.asarray(old_list[i], dtype=float))
                + (w_new[i] * np.asarray(new_list[i], dtype=float))
                for i in range(overlap_len)
            ]
            combined = smoothed + new_list[overlap_len:]
            self.cur_chunk = deque([a.copy() for a in combined], maxlen=None)
            self.k = 0

    def pop_next_action(self) -> np.ndarray | None:
        with self.lock:
            if len(self.cur_chunk) == 0:
                return None
            act = np.asarray(self.cur_chunk.popleft(), dtype=float)
            # Keep the most recently executed action; RTC uses it as the anchor
            # when a new chunk arrives late or the queue ran dry.
            self.last_action = act.copy()
            self.k += 1
            return act

    def peek_actions(self, count: int, *, pad_last: bool = True) -> np.ndarray | None:
        """Return the next ``count`` queued actions without consuming them.

        With ``pad_last=True`` the last queued action is repeated if the queue is
        shorter than ``count``; that is exactly the set of actions the client is
        expected to execute while the next inference is in flight.
        """
        with self.lock:
            if not self.cur_chunk:
                return None
            count = max(1, int(count))
            items = [np.asarray(a, dtype=float).copy() for a in list(self.cur_chunk)[:count]]
            if pad_last and len(items) < count:
                items.extend([items[-1].copy() for _ in range(count - len(items))])
            return np.stack(items, axis=0)

    def remaining(self) -> int:
        with self.lock:
            return len(self.cur_chunk)

    def integrate_rtc_chunk(
        self,
        actions_chunk: np.ndarray,
        consumed_steps: int,
        *,
        blend_steps: int = 0,
    ) -> bool:
        """Insert a chunk that was RTC-conditioned on the actions already executed.

        ``consumed_steps`` actions of this chunk were executed (or superseded) while
        inference ran, so they are dropped; the new queue starts at the first action
        that still lies in the future.  ``blend_steps`` linearly crossfades from the
        last executed action when the real delay exceeded the conditioned prefix.
        Returns ``True`` when the chunk was used.
        """
        chunk = np.asarray(actions_chunk, dtype=float)
        if chunk.ndim != 2 or len(chunk) == 0:
            return False
        with self.lock:
            consumed = max(0, min(int(consumed_steps), len(chunk)))
            if consumed >= len(chunk):
                # The whole chunk is already in the past; keep whatever is queued.
                return False
            new_actions = [chunk[i].copy() for i in range(consumed, len(chunk))]
            n = min(max(0, int(blend_steps)), len(new_actions))
            if n > 0 and self.last_action is not None:
                anchor = np.asarray(self.last_action, dtype=float)
                for i in range(n):
                    alpha = float(i + 1) / float(n + 1)
                    new_actions[i] = (1.0 - alpha) * anchor + alpha * new_actions[i]
            self.cur_chunk = deque(new_actions, maxlen=None)
            self.k = 0
            return True

    def has_any(self) -> bool:
        with self.lock:
            return len(self.cur_chunk) > 0

    def clear(self) -> None:
        with self.lock:
            self.cur_chunk.clear()
            self.last_action = None
            self.k = 0
