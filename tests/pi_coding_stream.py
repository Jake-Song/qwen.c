"""Exercise Pi SSE framing without a GPU or a vLLM installation."""

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

with patch.dict(
    sys.modules,
    {
        "vllm.entrypoints.openai.chat_completion.protocol": MagicMock(),
        "vllm.tool_parsers.qwen3_engine_tool_parser": MagicMock(),
    },
):
    from tools.pi_coding import qwen_server


class PiStreamTest(unittest.IsolatedAsyncioTestCase):
    def test_tokenizer_metadata_is_cached_per_model(self):
        raw = MagicMock(all_special_tokens=["<end>"], all_special_ids=[7])
        raw.get_vocab.return_value = {"word": 3, "<end>": 7}
        with patch.object(qwen_server.AutoTokenizer, "from_pretrained", return_value=raw) as load:
            tokenizer = qwen_server.load_tokenizer("fixture")
            load.assert_called_once_with("fixture", local_files_only=True)

        vocab = tokenizer.get_vocab()
        self.assertEqual(vocab, {"word": 3, "<end>": 7})
        self.assertIs(tokenizer.get_vocab(), vocab)
        raw.get_vocab.assert_called_once_with()
        with self.assertRaises(TypeError):
            vocab["word"] = 9
        self.assertEqual(tokenizer.all_special_tokens, ("<end>",))
        self.assertEqual(tokenizer.all_special_ids, (7,))
        self.assertIs(tokenizer.backend_tokenizer, raw.backend_tokenizer)
        self.assertIs(tokenizer.apply_chat_template, raw.apply_chat_template)
        self.assertEqual(len(tokenizer), len(raw))
        self.assertIs(tokenizer("word"), raw.return_value)

        other = MagicMock()
        other.get_vocab.return_value = {"word": 42}
        self.assertEqual(qwen_server.PiTokenizer(other).get_vocab()["word"], 42)
        self.assertEqual(vocab["word"], 3)

    async def test_single_token_is_sent_without_waiting_for_another(self):
        job = SimpleNamespace(id="pi", events=asyncio.Queue(), cached_tokens=0)
        request = SimpleNamespace(model="qwen35", tools=[], return_token_ids=True)
        response = qwen_server.ToolCompletion({}, None, MagicMock(), coalesce=True)
        with (
            patch.object(qwen_server, "Qwen3EngineToolParser") as parser,
            patch.object(qwen_server, "DecodeStream"),
        ):
            parser.return_value.extract_tool_calls_streaming.return_value = None
            stream = response.output(job, request, [10])
            await anext(stream)
            job.events.put_nowait({"type": "token", "token": 31})
            event = json.loads((await asyncio.wait_for(anext(stream), 1))[6:])
            self.assertEqual(event["choices"][0]["token_ids"], [31])
            await stream.aclose()

    async def test_queued_text_tool_and_finish(self):
        tool = {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}
        for return_ids in (True, False):
            with self.subTest(return_ids=return_ids):
                job = SimpleNamespace(id="pi", events=asyncio.Queue(), cached_tokens=0)
                for token in range(6):
                    job.events.put_nowait({"type": "token", "token": token})
                job.events.put_nowait({"type": "finish", "reason": "eos"})
                request = SimpleNamespace(
                    model="qwen35",
                    tools=[],
                    return_token_ids=return_ids,
                    stream_options=SimpleNamespace(include_usage=True),
                )
                response = qwen_server.ToolCompletion({}, None, MagicMock(), coalesce=True)
                parser = MagicMock()
                parser.finish_streaming.return_value = None
                parser.extract_tool_calls_streaming.side_effect = [
                    MagicMock(
                        tool_calls=data.get("tool_calls"), model_dump=lambda data=data, **kw: data
                    )
                    if data
                    else None
                    for data in (
                        {"content": "가"},
                        {},
                        {"content": "나"},
                        tool,
                        {},
                        {"content": "끝"},
                    )
                ]
                with (
                    patch.object(qwen_server, "Qwen3EngineToolParser", return_value=parser),
                    patch.object(qwen_server, "DecodeStream"),
                ):
                    wire = [s async for s in response.output(job, request, [10, 11])]
                self.assertEqual(wire[-1], "data: [DONE]\n\n")
                events = [json.loads(s[6:]) for s in wire[:-1]]
                self.assertEqual(events[-1]["usage"]["completion_tokens"], 6)
                choices = [e["choices"][0] for e in events[1:-1]]
                self.assertEqual(choices.pop()["finish_reason"], "tool_calls")
                self.assertEqual(
                    [c["delta"] for c in choices],
                    [
                        {"content": "가나"},
                        tool,
                        {"content": "끝"},
                    ],
                )
                if return_ids:
                    self.assertEqual([c["token_ids"] for c in choices], [[0, 1, 2], [3], [4, 5]])
                else:
                    self.assertTrue(all("token_ids" not in c for c in choices))
                self.assertEqual(parser.extract_tool_calls_streaming.call_count, 6)


if __name__ == "__main__":
    unittest.main()
