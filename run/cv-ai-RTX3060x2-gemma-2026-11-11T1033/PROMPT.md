# Prompts that launched this run

- Agent: Claude Code, model Opus 5.5 (`claude-opus-5-5`)
- Session: https://claude.ai/code/session_01TUXxp9tPfyq8CvQa2qS1wT
- Date: 2026-11-11
- Machine: cv-ai (2x NVIDIA GeForce RTX 3060, 12GB each)
- Code: branch `cuda-kv-cache-align` (PR #28, stacked on #25)

This run restarts the test sequence after the CUDA session was aligned with MLX. The earlier stopped run and its full prompt history are in `../cv-ai-RTX3060x2-gemma-2026-11-11/PROMPT.md`.

## Original prompt (verbatim)

> run the Gemma steps for CUDA, based on the Quickstart (steps 2, 3, 6 only). Base the code on PR 25. Do NOT change code without first making a note on the PR and obtaining approval, as this is coordinated across multiple machines (see comment on PR 25), including a separate MLX instance. Record the run in a `run/(machine-name)-(gpuname)-gemma-(isodate) directory, including the hardware specifications in a machine-readable json
>   format. Record this prompt (and your version) as well. Make a comment on the PR when you start, and when you end the task, with the same identifiers as the run/ directory.

## Instruction that started this run (verbatim)

> post the validation results on PR 25 when done, I approve the change here, move forward from there: once implemented, start the test sequence again.

## Follow-up instruction in the same session (answer to the agent's question about the GIS OOM)

> Propose chunked prefill (Recommended): Stop the run, post a note on PR 25 proposing 2048-token chunked prefill to match MLX, implement and validate it on PR #28, then restart the whole sequence under a new run ID.
