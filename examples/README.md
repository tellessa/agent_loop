# A small, free-to-run agent loop

[agent_loop.py](agent_loop.py) is an independent learning example.
It uses only Python's standard library (Python 3.9+).
It cannot control hardware, run shell commands, or read/write your project files.
No framework, API key, paid service, or dependency installation is needed.

## Run without a model

From the repository root in PowerShell:

```powershell
python .\examples\agent_loop.py
```

Mock mode makes **zero network requests**. It scripts the model's decisions but
executes the real Python tools and uses their actual results:

1. Model requests `lookup_price(item="apple")`; tool returns 80 cents.
2. Model sees that result and requests `calculate_total(80, 7)`.
3. Tool returns 560 cents; model answers "Seven apples cost $5.60."

This tests the harness, not model intelligence. Mock mode deliberately rejects
custom prompts rather than pretending to understand them. Edit `mock_chat` to
study other scripted responses. The test file has additional examples.

## Run a real model locally, without paid API calls

Install [Ollama for Windows](https://ollama.com/download/windows), start it, then:

```powershell
ollama pull qwen3:4b
python .\examples\agent_loop.py --backend ollama
python .\examples\agent_loop.py --backend ollama --prompt "What do twelve bananas cost?"
```

The model download needs internet access and several GB of disk space. Local
inference needs sufficient RAM; GPU acceleration is helpful but CPU execution
is possible and can be slow. There is no per-call service charge for local
inference, but your hardware/electricity costs still apply. Smaller models may
make unreliable tool decisions. The real-model answer is not predetermined.

The example posts to `http://127.0.0.1:11434/api/chat`, bypassing environment
HTTP proxies. It uses Ollama's **native** message format, not OpenAI's API.
Use a downloaded local tool-capable model. For strictly local operation, set
`OLLAMA_NO_CLOUD=1` in Windows user environment variables and restart Ollama.
Do not substitute a cloud-backed model; a localhost server alone does not mean
the model runs locally. No Ollama installation or model download is performed
by this script.

See the official [tool-calling guide](https://docs.ollama.com/capabilities/tool-calling)
and [local-only configuration](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features).

## What to study

Start with `run_agent`, then `execute_tool`, then the two backends:

```text
user task + tool schemas + conversation
                  |
                  v
              model call <-------------------+
                  |                          |
          tool calls present?                |
             /          \                    |
           no           yes                  |
           |             |                   |
      final answer   validate + run tools    |
                         |                   |
                    append results ----------+
```

The model only **requests** a tool. Your program decides what is allowed and
executes it. Tool schemas describe the interface; runtime validation still
checks actual arguments. Expected tool errors are printed and sent back to the
model so it can recover. Malformed responses and exhausted turn budgets fail
explicitly. There are at most eight model turns by default, eight tool calls per
turn, and a 120-second HTTP timeout. A turn means one model request, including
the request that produces the final answer.

This is the inner tool-calling loop often discussed in small-agent examples.
It is not a reproduction of Geoffrey Huntley's code or a complete "Ralph"
workflow: an outer loop can restart an agent with fresh context, persistent
files, and test feedback. Here, history lives in memory for one run.

There is deliberately no arbitrary shell tool, file editing, streaming, retry
system, persistent memory, or production sandbox. A final model answer is not
proof a task succeeded; a coding agent also needs independent tests/checks.

## Hello world with the Claude Agent SDK

[hello_agent_sdk.py](hello_agent_sdk.py) is a separate, minimal example of the
[Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview). The SDK
supplies the loop that `run_agent` writes by hand; your program sends a prompt
and reads messages as they arrive.

Unlike `agent_loop.py`, it needs Python 3.10+, a dependency, internet access,
and an Anthropic account, and **each run is billed or counts against your plan**.
With [uv](https://docs.astral.sh/uv/), the dependency is installed for you from
the comment block at the top of the script:

```powershell
$env:ANTHROPIC_API_KEY = "your-api-key"  # Skip if Claude Code is signed in
uv run .\examples\hello_agent_sdk.py
```

Without uv, run `pip install claude-agent-sdk` in a virtual environment, then
`python .\examples\hello_agent_sdk.py`. The first install downloads about 145 MB
because the SDK bundles Claude Code.

The script turns off the SDK's built-in tools (`tools=[]`) and ignores local
Claude settings (`setting_sources=[]`), so it can only reply with text.

## Tests

```powershell
python -m unittest examples.test_agent_loop -v
python .\examples\agent_loop.py --max-turns 1  # Expected error and exit code 1
```

The tests use no external services. They exercise real tool execution, message
history, multiple calls, errors, loop limits, and Ollama request serialization
with a mocked HTTP transport. They do not certify a real model's behavior.
