"""Tests for the executor that runs the most urgent job first."""

import threading
import unittest

from voice_agent.executor import (PRIORITY_BACKGROUND, PRIORITY_HEARING,
                                  PRIORITY_SPEECH, PriorityExecutor)


class PriorityExecutorTest(unittest.TestCase):
    """Jobs run lowest priority first, and in order within a priority."""

    def setUp(self) -> None:
        self.executor = PriorityExecutor("test")
        self.release = threading.Event()
        # The first job holds the worker, so the jobs after it queue up.
        self.executor.submit(PRIORITY_BACKGROUND, self.release.wait)

    def tearDown(self) -> None:
        self.release.set()
        self.executor.shutdown()

    def test_the_lowest_priority_number_runs_first(self) -> None:
        order: list[str] = []
        futures = [self.executor.submit(priority, order.append, name)
                   for priority, name in ((PRIORITY_BACKGROUND, "load"),
                                          (PRIORITY_SPEECH, "speech"),
                                          (PRIORITY_HEARING, "transcribe"),
                                          (PRIORITY_SPEECH, "more speech"),
                                          (PRIORITY_HEARING, "turn"))]
        self.release.set()
        for future in futures:
            future.result(timeout=5)
        self.assertEqual(order, ["transcribe", "turn", "speech",
                                 "more speech", "load"])

    def test_a_failure_reaches_the_caller(self) -> None:
        future = self.executor.submit(PRIORITY_SPEECH, int, "not a number")
        self.release.set()
        with self.assertRaises(ValueError):
            future.result(timeout=5)
