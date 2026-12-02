"""Unit tests for the RTC (real-time chunking) action buffer semantics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from rollout.buffer import StreamActionBuffer  # noqa: E402


def chunk(start: int, length: int = 6, dim: int = 2) -> np.ndarray:
    return np.arange(start, start + length, dtype=float)[:, None] * np.ones((1, dim))


class StreamActionBufferRTCTest(unittest.TestCase):
    def test_peek_pads_with_last_action(self) -> None:
        buffer = StreamActionBuffer(state_dim=2)
        buffer.integrate_rtc_chunk(chunk(0, 4), consumed_steps=0)
        peeked = buffer.peek_actions(6, pad_last=True)
        self.assertEqual(peeked.shape, (6, 2))
        np.testing.assert_allclose(peeked[:4], chunk(0, 4))
        np.testing.assert_allclose(peeked[4:], np.repeat(chunk(0, 4)[-1:], 2, axis=0))
        # Peeking must not consume anything.
        self.assertEqual(buffer.remaining(), 4)

    def test_integrate_drops_already_executed_prefix(self) -> None:
        buffer = StreamActionBuffer(state_dim=2)
        buffer.integrate_rtc_chunk(chunk(0, 6), consumed_steps=0)
        for _ in range(3):
            buffer.pop_next_action()
        inserted = buffer.integrate_rtc_chunk(chunk(100, 6), consumed_steps=3, blend_steps=0)
        self.assertTrue(inserted)
        # Actions 100, 101, 102 were superseded during inference; continue at 103.
        remaining = [buffer.pop_next_action() for _ in range(3)]
        np.testing.assert_allclose(np.stack(remaining), chunk(103, 3))

    def test_fully_consumed_chunk_is_ignored(self) -> None:
        buffer = StreamActionBuffer(state_dim=2)
        buffer.integrate_rtc_chunk(chunk(0, 4), consumed_steps=0)
        self.assertFalse(buffer.integrate_rtc_chunk(chunk(50, 4), consumed_steps=4))
        np.testing.assert_allclose(buffer.pop_next_action(), chunk(0, 1)[0])

    def test_blend_uses_last_executed_action(self) -> None:
        buffer = StreamActionBuffer(state_dim=2)
        buffer.integrate_rtc_chunk(chunk(0, 2), consumed_steps=0)
        buffer.pop_next_action()
        buffer.pop_next_action()  # last_action = 1.0
        self.assertTrue(
            buffer.integrate_rtc_chunk(chunk(10, 4), consumed_steps=0, blend_steps=2)
        )
        first = buffer.pop_next_action()
        second = buffer.pop_next_action()
        # alpha = 1/3 for index 0, 2/3 for index 1, anchored on 1.0.
        np.testing.assert_allclose(first, (2.0 / 3.0) * 1.0 + (1.0 / 3.0) * 10.0)
        np.testing.assert_allclose(second, (1.0 / 3.0) * 1.0 + (2.0 / 3.0) * 11.0)
        np.testing.assert_allclose(buffer.pop_next_action(), chunk(12, 1)[0])

    def test_pop_tracks_last_action(self) -> None:
        buffer = StreamActionBuffer(state_dim=2)
        buffer.integrate_rtc_chunk(chunk(0, 4), consumed_steps=0)
        buffer.pop_next_action()
        buffer.pop_next_action()
        np.testing.assert_allclose(buffer.last_action, chunk(0, 4)[1])


if __name__ == "__main__":
    unittest.main()
