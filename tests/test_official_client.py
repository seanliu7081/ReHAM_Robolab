import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("robolab")
from robolab.core.task.instruction import TrackedInstructionFields
from reham_robolab.eval_client import ReHAMInferenceClient
from reham_robolab.eval_debug import EpisodeEvaluator
from reham_robolab.eval_output import ensure_instruction_protocol
from reham_robolab.llm import AstraError


class TestClient(ReHAMInferenceClient):
    __test__ = False

    def __init__(self, policy):
        super().__init__(SimpleNamespace(model="test", effort="low", instruction_type=["specific"]))
        self.policy = policy
        self.calls = []
        self.device = "cpu"
        self.steps = 0
        self.q = np.zeros(8, dtype=np.float32)
        self.finished_policy = threading.Event()

    def _audit_calibration(self):
        return {}

    def hold_action(self):
        return self.q.copy()

    def _run_policy(self):
        self.rb = self
        self.harness = SimpleNamespace(
            close=lambda: None, log=lambda *args, **kwargs: None, astra=SimpleNamespace(stats=lambda: {}),
            seg=SimpleNamespace(calls=0, seconds=0), tm=SimpleNamespace(summary=lambda: {}),
        )
        try:
            return self.policy(self)
        finally:
            self.finished_policy.set()

    def step(self):
        self.calls.append(("before", self.steps))
        self._publish(np.ones(8, dtype=np.float32))
        self.steps += 1
        self.calls.append(("after", self.steps))


class OfficialClientTests(unittest.TestCase):
    def prepare(self, policy):
        client = TestClient(policy)
        env = SimpleNamespace(num_envs=1, device="cpu", episode_length_buf=np.zeros(1, dtype=int),
                              all_terminated=False)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(client.close)
        client.bind_environment(env, object(), folder.name)
        instruction = TrackedInstructionFields({"specific": "Test instruction"})
        client.prepare_episode(0, instruction)
        self.assertEqual(instruction.instruction_fields_used, ["specific"])
        self.assertEqual(client.instruction, "Test instruction")
        self.assertEqual(client.calls, [])
        return client, env

    def test_policy_exit_holds_until_official_termination(self):
        for reason in ("finished", "blocked", "call_budget", "timeout", "model_error"):
            with self.subTest(reason=reason):
                def policy(client):
                    client.step()
                    return reason

                client, env = self.prepare(policy)
                for i in range(4):
                    action = client.infer(None, None)["action"]
                    np.testing.assert_equal(action, np.ones(8) if i == 0 else client.q)
                    if i == 0:
                        # Policy must still be parked while the owner has the action.
                        self.assertEqual(client.calls, [("before", 0)])
                    env.episode_length_buf[0] += 1
                    client.q = np.full(8, i + 1.5)
                env.all_terminated = True
                client.reset()
                self.assertEqual(client.calls, [("before", 0), ("after", 1)])
                self.assertEqual(client.episode_metadata()["reham_exit_reason"], reason)
                self.assertEqual(client.episode_metadata()["policy_active_steps"], 1)
                self.assertEqual(client.steps, 4)

    def test_termination_wakes_parked_policy(self):
        def policy(client):
            for _ in range(20):
                client.step()
            self.fail("continued policy execution past freeze")

        client, env = self.prepare(policy)
        for _ in range(3):
            client.infer(None, None)
            env.episode_length_buf[0] += 1
        env.all_terminated = True
        client.reset()
        self.assertTrue(client.finished_policy.is_set())
        self.assertEqual(client.episode_metadata()["reham_exit_reason"], "environment_terminated")
        self.assertEqual(client.episode_metadata()["policy_active_steps"], 3)
        self.assertEqual(client.steps, 3)
        self.assertEqual(client.calls[-1], ("before", 2))

    def test_transport_failure_does_not_publish_first_action(self):
        def policy(client):
            client.harness.model_error = AstraError("throttled", status=429)
            return "model_error"

        client, env = self.prepare(policy)
        with self.assertRaises(AstraError):
            client.infer(None, None)
        client.reset()
        self.assertTrue(AstraError("throttled", status=429).infrastructure)
        self.assertFalse(AstraError("invalid response", code="json").infrastructure)
        self.assertEqual(client.steps, 0)
        self.assertEqual(env.episode_length_buf[0], 0)

    def test_zero_motion_policy_finish_and_post_motion_transport_failure_hold(self):
        for active_steps in (0, 1):
            def policy(client):
                for _ in range(active_steps):
                    client.step()
                if active_steps:
                    client.harness.model_error = AstraError("network disconnected", code="network")
                    return "model_error"
                return "finished"

            client, env = self.prepare(policy)
            for _ in range(3):
                client.infer(None, None)
                env.episode_length_buf[0] += 1
            env.all_terminated = True
            client.reset()
            self.assertEqual(client.episode_metadata()["policy_active_steps"], active_steps)
            self.assertEqual(client.steps, 3)

    def test_cuda_oom_retries_unstarted_episode_and_holds_an_active_one(self):
        for active in (False, True):
            def policy(client):
                if active:
                    client.step()
                raise torch.OutOfMemoryError("model allocation")

            client, env = self.prepare(policy)
            if active:
                client.infer(None, None)
                env.episode_length_buf[0] += 1
                np.testing.assert_equal(client.infer(None, None)["action"], client.q)
                env.episode_length_buf[0] += 1
                env.all_terminated = True
                client.reset()
                self.assertEqual(client.episode_metadata()["reham_exit_reason"], "infrastructure_error")
            else:
                with self.assertRaises(torch.OutOfMemoryError):
                    client.infer(None, None)
                client.reset()
                self.assertEqual(env.episode_length_buf[0], 0)

    def test_debug_score_and_unfinished_step(self):
        evaluator = EpisodeEvaluator()
        info = {"status": 248, "completed": 0, "total": 1, "score": 0.5}
        self.assertEqual(evaluator._extract_score(info), 0.5)
        self.assertEqual(evaluator.result_step({"step": None}, physical_steps=12), 12)

    def test_resume_after_torn_final_result_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ensure_instruction_protocol(folder, "default")
            table = folder / "episode_results.jsonl"
            committed = b'{"instruction_type":"default","episode":0}\n'
            partial = committed + b'{"episode":1,'
            table.write_bytes(partial)
            ensure_instruction_protocol(folder, "default")
            self.assertEqual(table.read_bytes(), committed)
            backup = next((folder / ".incomplete").rglob(table.name))
            self.assertEqual(backup.read_bytes(), partial)

    def test_different_instruction_type_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ensure_instruction_protocol(folder, "specific")
            ensure_instruction_protocol(folder, "specific")
            with self.assertRaisesRegex(ValueError, "Different instruction"):
                ensure_instruction_protocol(folder, "vague")
