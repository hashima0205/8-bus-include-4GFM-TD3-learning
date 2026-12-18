import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from train_vsm import EventReplay, ingest


class TestSchedule(unittest.TestCase):
    def test_carry_and_terminal_masks(self):
        agent = SimpleNamespace(replay_memory=EventReplay(), update_step=Mock())
        clock = dict(episodes=0, steps=0, eligible=0, updates=0, ready=False)
        for _ in range(30):
            ingest(agent, np.zeros((21, 27)), clock, 2)
        self.assertEqual(agent.update_step.call_count, 0)
        first = np.zeros((14, 27))
        first[2:, 24] = 1
        first[13:, 25] = 1
        ingest(agent, first, clock, 2)
        self.assertEqual(agent.update_step.call_count, 6)
        np.testing.assert_array_equal(agent.replay_memory.reward[600:613].sum(0), [1, 1])
        np.testing.assert_array_equal(agent.replay_memory.not_done[601], [0, 1])
        np.testing.assert_array_equal(agent.replay_memory.not_done[612], [0, 0])
        ingest(agent, np.zeros((12, 27)), clock, 2)
        self.assertEqual(agent.update_step.call_count, 12)
        self.assertEqual(clock['eligible'], 24)

if __name__ == "__main__":
    unittest.main()
