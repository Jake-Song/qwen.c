"""Run with python tests/pi_coding_replay.py."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/pi_coding"))
import replay


class PiReplayTest(unittest.TestCase):
    def test_http_and_stream_rejections(self):
        endpoint = "http://127.0.0.1/v1/chat/completions"
        case = ("test/1", b"{}")
        exc = HTTPError(endpoint, 429, "overloaded", {}, io.BytesIO(b"queue full"))
        with patch.object(replay, "urlopen", side_effect=exc):
            rejected = replay.send(endpoint, case)
        data = json.dumps({"error": {"message": "engine busy", "code": 503}}).encode()
        stream = io.BytesIO(b"data: " + data + b"\n\ndata: [DONE]\n\n")
        stream.status = 200
        with patch.object(replay, "urlopen", return_value=stream):
            interrupted = replay.send(endpoint, case)
        rows = [dict(row, dispatch_ms=0) for row in (rejected, interrupted)]
        result = replay.summarize(rows, 1)
        self.assertEqual(result["status_counts"], {"200": 1, "429": 1})
        self.assertEqual(result["stream_error_counts"], {"503": 1})
        self.assertEqual(result["other_failures"], 0)
        self.assertEqual(result["completed"], 0)

    def test_tokens_in_one_event_share_an_arrival_time(self):
        row = {
            "status": 200,
            "events": [[8, 2], [12, 2]],
            "input_tokens": 10,
            "output_tokens": 4,
            "duration_ms": 14,
            "dispatch_ms": 0,
            "cached_tokens": None,
        }
        result = replay.summarize([row], 1)
        self.assertEqual(result["ttft_ms"]["p50"], 8)
        self.assertEqual(result["itl_samples"], 3)
        self.assertEqual(result["itl_ms"]["p50"], 0)
        self.assertEqual(result["chunk_ms"]["p50"], 4)


if __name__ == "__main__":
    unittest.main()
