"""Offline regression tests for the educational loop."""

import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from examples import agent_loop as agent


def call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def reply(*calls, content=""):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


class AgentLoopTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def test_mock_executes_real_tools_without_network(self):
        histories = []

        def chat(messages):
            histories.append(copy.deepcopy(messages))
            return agent.mock_chat(messages)

        with patch.object(agent, "build_opener", side_effect=AssertionError("Network used")):
            answer = agent.run_agent(agent.PROMPT, chat)
        self.assertEqual(answer, "Seven apples cost $5.60.")
        self.assertEqual(len(histories), 3)
        self.assertEqual(
            [m["role"] for m in histories[-1]],
            ["system", "user", "assistant", "tool", "assistant", "tool"],
        )
        self.assertEqual(json.loads(histories[-1][-1]["content"]), {"total_cents": 560})

    def test_mock_consumes_actual_tool_results(self):
        with patch.dict(agent.PRICES, apple=90):
            self.assertEqual(
                agent.run_agent(agent.PROMPT, agent.mock_chat),
                "Seven apples cost $6.30.",
            )

    def test_multiple_calls_and_assistant_metadata_are_preserved(self):
        first = reply(call("lookup_price", {"item": "apple"}),
                      call("lookup_price", {"item": "banana"}))
        first["thinking"] = "Need two prices."
        responses = iter([first, reply(content="Done")])
        histories = []

        def chat(messages):
            histories.append(copy.deepcopy(messages))
            return next(responses)

        self.assertEqual(agent.run_agent("Compare prices", chat), "Done")
        history = histories[-1]
        self.assertEqual(history[2], first)
        self.assertEqual([m["tool_name"] for m in history[3:]], ["lookup_price"] * 2)
        self.assertEqual(json.loads(history[4]["content"]), {"unit_price_cents": 35})

    def test_tool_errors_are_visible_and_allow_recovery(self):
        responses = iter([
            reply(call("lookup_price", {"item": "pear"})),
            reply(call("lookup_price", {"item": "apple"})),
            reply(content="Recovered"),
        ])
        histories = []

        def chat(messages):
            histories.append(copy.deepcopy(messages))
            return next(responses)

        self.assertEqual(agent.run_agent("Price?", chat), "Recovered")
        self.assertIn("error", json.loads(histories[1][-1]["content"]))
        self.assertIn("Unknown item", self.output.getvalue())

    def test_invalid_tool_arguments(self):
        cases = [
            call("shell", {"command": "anything"}),
            call("lookup_price", {}),
            call("lookup_price", {"item": []}),
            call("lookup_price", {"item": "apple", "extra": 1}),
            call("lookup_price", "{invalid"),
            call("lookup_price", []),
            call("calculate_total", {"unit_price_cents": True, "quantity": 1}),
            call("calculate_total", {"unit_price_cents": 80, "quantity": -1}),
            call("calculate_total", {"unit_price_cents": 80, "quantity": 1.5}),
            call("calculate_total", {"unit_price_cents": 80, "quantity": 1_000_001}),
        ]
        for tool_call in cases:
            with self.subTest(tool_call=tool_call):
                self.assertIn("error", json.loads(agent.execute_tool(tool_call)["content"]))

    def test_json_string_arguments_and_zero_quantity(self):
        result = agent.execute_tool(call(
            "calculate_total", '{"unit_price_cents": 80, "quantity": 0}'
        ))
        self.assertEqual(json.loads(result["content"]), {"total_cents": 0})

    def test_malformed_responses_fail_explicitly(self):
        for response in [None, {"role": "user"}, reply(), reply(content=12),
                         {"role": "assistant", "tool_calls": {}},
                         reply({}), reply(call(None, {})),
                         reply(*[call("lookup_price", {"item": "apple"})] * 9)]:
            with self.subTest(response=response), self.assertRaises(ValueError):
                agent.run_agent("test", lambda messages, response=response: response)

    def test_turn_limit_counts_model_requests(self):
        with self.assertRaisesRegex(RuntimeError, "after 2 model turns"):
            agent.run_agent(agent.PROMPT, agent.mock_chat, max_turns=2)
        with self.assertRaisesRegex(ValueError, "positive"):
            agent.run_agent(agent.PROMPT, agent.mock_chat, max_turns=0)

    def test_ollama_transport_payload_and_response(self):
        response = {"message": reply(content="Hello")}
        with patch.object(agent, "build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(json.dumps(response).encode())
            messages = [{"role": "user", "content": "Hello"}]
            self.assertEqual(agent.ollama_chat(messages, "qwen3:4b"), response["message"])
            request = opener.return_value.open.call_args.args[0]
            payload = json.loads(request.data)
            self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
            self.assertEqual(payload["messages"], messages)
            self.assertEqual(payload["tools"], agent.TOOLS)
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["model"], "qwen3:4b")
            self.assertEqual(opener.return_value.open.call_args.kwargs["timeout"], 120)

    def test_ollama_errors_do_not_fall_back_to_mock(self):
        for body in ['[]', '{}', '{"error":"model missing"}', 'not json']:
            with self.subTest(body=body), patch.object(agent, "build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(body.encode())
                with self.assertRaises((ValueError, RuntimeError)):
                    agent.ollama_chat([], "missing")
        with patch.object(agent, "build_opener") as opener:
            opener.return_value.open.side_effect = URLError("offline")
            with self.assertRaises(URLError):
                agent.ollama_chat([], "missing")


if __name__ == "__main__":
    unittest.main()
