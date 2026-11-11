# Prompts for this run

- Agent: Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`)
- Operator: Lars Vilhuber

## Prompt 1 (2026-11-11, around 13:25Z): the original task, run first as `il-lv39-m1-m4max40c-gemma-2026-11-11` on `cd9c146`

> we have consolidated various threads, and rebased the test sequence in PR25. run the Gemma steps for MLX, based on the Quickstart (steps 2, 3, 6 only). Base the code on PR 25. Do NOT change code without first making a note on the
>   PR and obtaining approval, as this is coordinated across multiple machines (see comment on PR 25), including a separate MLX instance and various CUDA instances. Record the run in a `run/(machine-name)-(gpuname)-gemma-(isodate) directory, including the hardware specifications in a machine-readable json format. Record this prompt (and your version) as well. Make a comment on the PR when you start, and when you end the task, with the same identifiers as
>   the run/ directory.

## Prompt 2 (2026-11-11, around 15:34Z): triggered this restart

> the RTX3600 agent found issues with code alignment. See PR25. Start a background check that looks at PR #25 every 10 minutes for up to 12
>   hours and alerts you when the PR's code changes, a new branch appears, or that agent posts a new comment. When the approved change is published, you will apply it here, and restart.

The approved change was already published as PR #28 (`cuda-kv-cache-align` @ `618f703`). The coordination comment https://github.com/floswald/llm-randomness/pull/25#issuecomment-6800038098 asks every machine to rerun steps 2, 3 and 6 on that branch. This run does that.

Lars + Claude (Opus 5.5) on il-lv39-m1
