# Agent loop development handoff

Exported 2026-10-31. This is a standalone learning example, not the original
repository or its hardware-control software.

## Included files

- [examples/agent_loop.py](examples/agent_loop.py): small Python tool-calling loop.
- [examples/test_agent_loop.py](examples/test_agent_loop.py): offline tests.
- [examples/README.md](examples/README.md): detailed explanation and commands.
- This handoff: useful context summarized from the development conversation,
  not a verbatim transcript.

## Start on another computer

No pip dependencies are required.

From the extracted root:

```powershell
python .\examples\agent_loop.py
python -m unittest examples.test_agent_loop -v
```

If Windows does not provide a `python` command, use `py -3` instead.
On macOS/Linux, use `python3` and forward slashes in the script path.
The source machine's `.312-venv` environment is intentionally not included;
virtual environments are not portable and are unnecessary for this example.

## Context and intent from the conversation

The original request was to explore the roughly 200-line tool-calling agent
loops discussed by people such as Geoffrey Huntley, without paying for API
calls, and to provide mock responses for offline study.

The implementation has two interchangeable backends:

1. Default `mock`: scripted model decisions, zero network requests, real
   execution of the price-lookup and total-calculation tools. It demonstrates
   seven apples costing $5.60 and deliberately rejects custom prompts.
2. Optional `ollama`: sends conversation history and tool schemas to Ollama's
   native local `/api/chat` endpoint. This runs the same agent loop with actual
   model decisions.

Study `run_agent` first: ask the model, preserve its message, execute requested
tools, append tool results, and repeat until a final answer or turn limit.
Then study `execute_tool`, `mock_chat`, and `ollama_chat`.

This demonstrates the inner tool-calling loop, not a reproduction of Huntley's
code or a complete "Ralph" outer workflow that restarts agents with fresh
context, persistent files, and test feedback.

## Optional real model

Install and start Ollama, then run:

```powershell
ollama pull qwen3:4b
python .\examples\agent_loop.py --backend ollama
python .\examples\agent_loop.py --backend ollama --prompt "What do twelve bananas cost?"
```

Downloaded local models have no per-call API charge, but need disk space,
RAM, and compute/electricity. Smaller models can make unreliable tool choices.
There is no hosted-service account or API key needed for the default local path.
For strictly local operation, configure `OLLAMA_NO_CLOUD=1` for the Ollama
server and restart it. A localhost API endpoint alone does not prove inference
is local; do not select a cloud-backed model.

Official references:

- https://ollama.com/download/windows
- https://docs.ollama.com/capabilities/tool-calling
- https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features

## Validation and limitations

During initial development, all 10 offline unit tests passed on Python 3.12.4.
The default mock completed successfully with the $5.60 answer. CLI checks
confirmed turn-limit failure (exit 1), rejection of custom mock prompts
(exit 2), and rejection of a cloud model tag (exit 2).

The tests cover message history, multiple tool calls, metadata preservation,
tool errors and recovery, invalid arguments/responses, turn limits, and Ollama
request serialization using a mocked HTTP transport.

Actual Ollama/model execution was not validated on the source computer;
Ollama was not available on PATH. Python 3.9 runtime compatibility was not
separately tested. Mock success establishes harness behavior, not model quality.

The example intentionally has no shell execution, project file access,
hardware control, streaming, persistent memory, automatic retries, or
production sandbox. Tool names are allowlisted and arguments validated.
Do not treat an LLM's final answer as independent proof of task completion.

## Continuing development

Keep the offline tests as a baseline. Experiment with scripted responses in
`mock_chat` before trying a real model. Any additional tool should have a
schema, explicit dispatch, runtime validation, and tests. Keep potentially
destructive tools out of the default study example.

No model weights, credentials, virtual environments, build outputs, unrelated
repository files, or hardware dependencies are included.
