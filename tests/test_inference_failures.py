from contextlib import nullcontext
from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from reham_robolab.droid_sim import ALL_CAMERAS, Frame
from reham_robolab.llm import AstraClient, AstraError
from reham_robolab.measure import measure


def response_stream(output):
    response = {"output": [{"type": "message", "content": [{"type": "output_text", "text": output}]}],
                "usage": {"input_tokens": 20, "output_tokens": 10, "output_tokens_details": {"reasoning_tokens": 4}}}
    envelope = {"type": "response.completed", "response": response}
    return nullcontext([("data: " + json.dumps(envelope) + "\n").encode(), b"\n"])


def interrupted_stream():
    yield b"event: response.output\n"
    raise IncompleteRead(b"partial JSON")


class InferenceFailureTests(unittest.TestCase):
    @patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False)
    @patch("reham_robolab.llm.time.sleep")
    @patch("reham_robolab.llm.build_opener")
    @patch("reham_robolab.llm.SubscriptionCredentials")
    def test_sse_disconnect_retry_and_all_reported_tokens(self, credentials, opener, sleep):
        credentials.return_value.access_token.return_value = "offline-test"
        opener.return_value.open.side_effect = [
            nullcontext(interrupted_stream()), response_stream("invalid"), response_stream("{}"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            client = AstraClient(Path(folder), effort="high", retries=2)
            _, record = client.call("test", "", [], {})
            self.assertEqual(record["errors"][0]["code"], "network")
            self.assertEqual(record["attempts"], 3)
            stats = client.stats()
            for name, expected in {"attempts": 3, "calls": 1, "ok": 1, "effort": "high",
                                   "input_tokens": 40, "output_tokens": 20, "reasoning_tokens": 8}.items():
                self.assertEqual(stats[name], expected)
            self.assertEqual(json.loads(opener.return_value.open.call_args.args[0].data)["reasoning"]["effort"], "high")
            opener.return_value.open.side_effect = OSError("unreachable")
            with self.assertRaises(AstraError) as exc:
                client.call("test", "", [], {})
            self.assertTrue(exc.exception.infrastructure)
            self.assertEqual(client.stats()["attempts"], 6)

    def test_primary_and_crossview_sam_oom_are_not_measurement_feedback(self):
        rgb = np.zeros((3, 3, 3), np.uint8)
        mask = np.ones((3, 3), bool)
        frames = [Frame(name, rgb, np.ones((3, 3)), np.eye(3), np.eye(4), ~mask, 0, np.zeros(9))
                  for name in ALL_CAMERAS]
        req = {"id": "m", "kind": "point", "view": ALL_CAMERAS[0], "frame_id": 0,
               "pixel": [1, 1], "region": None, "query": "object"}
        for effects in ([torch.OutOfMemoryError("load")], [[(mask, 1.0)], torch.OutOfMemoryError("crossview")]):
            seg = SimpleNamespace(detect=Mock(side_effect=effects))
            with self.assertRaises(torch.OutOfMemoryError):
                measure(frames, [req], 0, seg)
        seg = SimpleNamespace(detect=Mock(return_value=[]))
        self.assertEqual(measure(frames, [req], 0, seg)["results"][0]["reason"], "requested_mask_unobserved")

    @patch("reham_robolab.llm.build_opener")
    @patch("reham_robolab.llm.SubscriptionCredentials")
    def test_openai_api_key_auth_from_env_and_explicit(self, credentials, opener):
        opener.return_value.open.side_effect = [response_stream("{}"), response_stream("{}")]
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-env-test"}, clear=False):
                client = AstraClient(Path(folder))
                self.assertEqual(client.auth_mode, "api_key")
                credentials.assert_not_called()
                client.call("test", "", [], {})
                req_env = opener.return_value.open.call_args.args[0]
                self.assertEqual(req_env.get_header("Authorization"), "Bearer sk-env-test")
            with patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False):
                client2 = AstraClient(Path(folder), api_key="sk-direct-test")
                self.assertEqual(client2.auth_mode, "api_key")
                credentials.assert_not_called()
                client2.call("test", "", [], {})
                req_direct = opener.return_value.open.call_args.args[0]
                self.assertEqual(req_direct.get_header("Authorization"), "Bearer sk-direct-test")
