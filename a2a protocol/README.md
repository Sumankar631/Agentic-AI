# A2A Blog Writer

This folder contains a local Agent2Agent (A2A) writer demo. The server exposes a writer agent on `127.0.0.1:9999`; the client sends it a prompt, and the agent runs the LangGraph workflow in `blog_generation_hands_off.py` and prints the resulting draft.

## Files

- `writer_server.py` — A2A server and writer agent executor.
- `client_agent.py` — sends a prompt to the local server and prints its response.
- `blog_generation_hands_off.py` — researcher, writer, and supervisor LangGraph workflow.
- `run_a2a.sh` — starts the server, waits until it is ready, runs the client, and stops the server (Bash).

## Requirements and setup

Use Python 3.10 or later. From the project root (the parent folder of `a2a protocol`), install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The workflow uses `ChatOpenAI`. Configure the credentials required by the model in the project-root `.env` file. For the default OpenAI-compatible configuration, add:

```text
OPENAI_API_KEY=your_api_key
```

Keep `.env` private; do not commit API keys.

## Run automatically with Bash

From the project root, run:

```bash
bash "./a2a protocol/run_a2a.sh"
```

Use Git Bash on Windows or Bash on Linux/WSL. WSL requires a Linux-compatible Python environment with the dependencies installed, and `curl` must be available. Set `PYTHON=/path/to/python` before running the script to choose a specific interpreter.

The script checks the agent card before starting the client and stops the server when the run finishes. The client makes a live model request.

## Run manually with PowerShell

Open two PowerShell terminals at the project root, with the project environment active. Start the server in the first:

```powershell
python ".\a2a protocol\writer_server.py"
```

Then run the client in the second:

```powershell
python ".\a2a protocol\client_agent.py"
```

Stop the server with `Ctrl+C` when done. The server listens on `127.0.0.1:9999`; ensure that port is free before starting it.
