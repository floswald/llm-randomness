# Recipe: add a new model (e.g. `jev`) to the sentiment analysis

This recipe adds one more LLM to Part 2 of the paper: the model classifies the sentiment of the
10-K excerpts of 100 S&P 500 firms, each request is repeated 200 times, and the 2025 stock
returns are regressed on the labels of each run, giving one t-statistic per run.

Throughout, `jev` stands for the new model. Replace it (and `JEV`) with the real name. Repeat
steps 4–9 once per extra model.

The recipe assumes that the model is served behind an **OpenAI-compatible chat-completions API**:
a base URL, an API key and a model ID. Most hosted providers work this way (Mistral, Together,
Groq, Fireworks, OpenRouter, Anthropic's compatibility endpoint, etc.), and so does an
open-weight model that you serve yourself with vLLM, llama.cpp or Ollama. If the model has
a Responses-style API with no temperature parameter, copy the OpenAI GPT provider instead of
the DeepSeek one (see the note in step 4).

---

## 1. Make a fork

```bash
gh repo fork floswald/llm-randomness --clone
cd llm-randomness
git checkout -b add-jev
```

(Without the `gh` CLI, click "Fork" on https://github.com/floswald/llm-randomness and then
`git clone` your fork.)

## 2. Download the data from Zenodo

The archived data lives in the replication-package deposit,
[10.5281/zenodo.24198290](https://doi.org/10.5281/zenodo.24198290). You only need
`llm-randomness-data.zip` (37 MB). **Do not** download the two Gemma weight deposits; they are
not needed to add a new API model.

The zip unpacks into a folder called `llm-randomness/`, the same name as your clone. To avoid
a clash, unpack it into a separate, empty directory and copy `data/` across:

```bash
mkdir -p /tmp/llmr-zenodo
curl -L -o /tmp/llmr-zenodo/llm-randomness-data.zip \
  "https://zenodo.org/records/24198290/files/llm-randomness-data.zip?download=1"
unzip -q /tmp/llmr-zenodo/llm-randomness-data.zip -d /tmp/llmr-zenodo
rsync -a /tmp/llmr-zenodo/llm-randomness/data/ ./data/
```

You need the following inputs, and all of them are in that zip:

- `data/sec_filings/item1_and_item1a_excerpts/*.txt`: the 100 excerpts that are sent to the model;
- `data/yahoo_returns_annual.csv`: the 2025 returns used in the regressions. They are read
  offline, so no Yahoo download is needed;
- `data/protocol_results/`: the DeepSeek, GPT and Gemma labels from the paper, used for comparison.

## 3. Set up the environment

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and `make`, then:

```bash
uv sync                    # Python 3.13.5 and locked dependencies into .venv
cp .env.example .env
```

The `Makefile` stops if `.venv/bin/python` is missing, so run `uv sync` first.

Add the key of the new model to `.env`, and an empty placeholder for it to `.env.example`
(that file is committed, so never put a real key there):

```
JEV_API_KEY=...
```

Check that the deposited exhibits rebuild before you change anything:

```bash
make exhibits
uv run pytest
```

> **Never run `make all`, `make labels`, `make labels-local` or `make download`.** These
> targets download about 19 GB of Gemma weights, need Apple Silicon or an NVIDIA GPU, and re-run the
> paid DeepSeek and GPT jobs. Use only the single targets listed below.

## 4. Add a provider module

Copy the DeepSeek provider. It is a chat-completions client with two temperature conditions:
the API default (temperature omitted) and `0.0`.

```bash
cp src/llm_randomness/providers/deepseek.py src/llm_randomness/providers/jev.py
```

Then edit `src/llm_randomness/providers/jev.py`:

| What | Change it to |
|---|---|
| `MODEL_ID` | the provider's exact model ID, e.g. `"jev-1-large"` |
| `RESULTS_DIR` | `Path("./results_jev")` |
| `build_client()` | `OpenAI(api_key=api_key, base_url="https://<provider>/v1", max_retries=5)` |
| `THINKING_DISABLED` / `extra_body=` in `call_one()` | this is a DeepSeek-specific switch. Replace it with the new provider's own way of turning off reasoning, or remove it (see the "reasoning models" note below) |
| `TEMPERATURES` | keep `[None, 0.0]` if the API accepts a temperature. Use `[None]` if it does not |
| `finish_reason` checks in `call_one()` | keep `"content_filter"`. `"insufficient_system_resource"` is DeepSeek-only and harmless to keep |
| docstring and comments | say which model this is |

**Output file names.** `combine_results()`, `run_regressions()` and `plot_tstat_distribution()`
build file names from `MODEL_ID.replace('.', '').replace('-', '_')`. If the model ID contains
a `/` (as OpenRouter IDs such as `vendor/model` do), the path breaks. Sanitize the ID in all three
places, for example by also replacing `/` with `_`.

**Parsing the labels.** `digitize_sentiment()` in the DeepSeek module codes any unparseable answer
as neutral (0). The GPT module (`openai_gpt.py`) drops unparseable answers instead. Keep one of the two
rules and write down which one you used.

**Reasoning ("decision") models: read this before you pay for calls.**

- The protocol caps the output at `max_tokens=10`. A model that reasons before it answers
  uses up that budget while reasoning and returns empty content. Every label then becomes
  "neutral", and nothing in the run fails loudly.
- Thinking modes often **ignore the temperature without raising an error**. DeepSeek does
  this, which is why the code sends `THINKING_DISABLED` on every call. If reasoning stays on,
  the two temperature conditions no longer mean anything.
- Turn reasoning off if the API allows it (e.g. `reasoning_effort="none"`, a `thinking`
  flag, or a non-reasoning variant of the model). If it cannot be turned off, raise
  `max_tokens` to cover the reasoning, take only the final answer, and set `TEMPERATURES = [None]`.
  Report which of the two options you chose.

*Responses-style API with no temperature (like GPT 5.6):* copy
`src/llm_randomness/providers/openai_gpt.py` and `scripts/run_protocol_openai_gpt.py` instead.
That provider has a single condition and uses `regress_one_run()`. In step 8, copy
`reconstruct_gpt_plot.py` instead of the DeepSeek plot.

## 5. Add a runner script

```bash
cp scripts/run_protocol_deepseek.py scripts/run_protocol_jev.py
```

In `scripts/run_protocol_jev.py`:

- `from llm_randomness.providers import deepseek as ds` becomes `from llm_randomness.providers import jev as ds`
- `DEEPSEEK_API_KEY` becomes `JEV_API_KEY` (in two places)
- update the docstring.

## 6. Register the model in the pipeline

**`scripts/protocol_data.py`**: add the folder that the exhibits read:

```python
PROTOCOL_JEV_DIR = PROTOCOL_DATA_ROOT / "protocol_results_jev_sentiment"
```

**`scripts/promote_labels.py`**: add the model in **three** places:

```python
from protocol_data import (..., PROTOCOL_JEV_DIR)

API_RUNS = {
    "deepseek": (ROOT / "results_deepseek", PROTOCOL_DEEPSEEK_DIR),
    "gpt": (ROOT / "results_openai", PROTOCOL_GPT_DIR),
    "jev": (ROOT / "results_jev", PROTOCOL_JEV_DIR),
}
...
p.add_argument("model", choices=["deepseek", "gpt", "gemma", "jev"])
```

**`Makefile`**: add a target. Leave out the crosscheck step, because there is no deposited
`jev` run to compare against. Also add `labels-jev` to the `.PHONY` list.

```make
labels-jev: # needs JEV_API_KEY
	$(PYTHON) scripts/run_protocol_jev.py --results-dir results_jev
	$(PYTHON) scripts/promote_labels.py jev
```

(The recipe lines must start with a tab.) Do **not** add `labels-jev` to `labels-remote`.
Otherwise `make labels` would also re-run DeepSeek and GPT.

**`.gitignore`**: add `results_jev/`.

## 7. Add a test

Every new feature needs a test. Add tests to `tests/test_providers.py` that pin down the exact
request payload with a fake client, as the DeepSeek tests do: the model ID, the reasoning
switch, the omitted temperature key when `temperature=None`, and `temperature=0.0` when it is set.
For example:

```python
from llm_randomness.providers import jev

def test_jev_omits_temperature_key_when_none():
    client = FakeDeepseekClient()          # the fake client already in the file works for any chat API
    jev.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=None)
    assert "temperature" not in client.calls[0]
    assert client.calls[0]["model"] == jev.MODEL_ID
```

Mark any test that makes a live API call with `@pytest.mark.paid_api`, so that it is skipped by
default. Run the suite:

```bash
uv run pytest
```

## 8. Add the figure (and, optionally, the tables)

```bash
cp scripts/reconstruct_original_deepseek_plot.py scripts/reconstruct_jev_plot.py
```

In the copy:

- `from llm_randomness.providers import deepseek as ds` becomes `... import jev as ds`
- `PROTOCOL_DEEPSEEK_DIR` becomes `PROTOCOL_JEV_DIR` (in the import and in `main()`)
- the output name becomes `"jev_tstat_distribution.pdf"`
- `DEFAULT_TEMPERATURE` becomes the provider's documented default temperature (it is only used in the legend).
- If you kept only one condition (`TEMPERATURES = [None]`), start from `reconstruct_gpt_plot.py` instead.

Add the plot script to the `figures:` target in the `Makefile`:

```make
	$(PYTHON) scripts/reconstruct_jev_plot.py
```

Optionally, add the model to the summary tables. `scripts/variance_diagnostics.py`
(`regress_deepseek`/`variance_summary`) and `scripts/label_instability.py` hardcode the two API
models. Add a `jev` block to each by copying the DeepSeek block. **Do not change** the built-in
DeepSeek check in `label_instability.py` ("exactly 2 firms disagree at temperature 0"). It checks
the paper's numbers.

## 9. Smoke test on a few firms, then run the full job

First make a cheap test run: 3 firms and 1 run per condition, written to a throwaway folder.

```bash
mkdir -p /tmp/jev-smoke
ls data/sec_filings/item1_and_item1a_excerpts/*.txt | head -3 | xargs -I{} cp {} /tmp/jev-smoke/
uv run python scripts/run_protocol_jev.py --n-runs 1 \
    --filings-dir /tmp/jev-smoke --results-dir /tmp/jev-smoke-results --skip-regression
cat /tmp/jev-smoke-results/*.csv
```

Check that the `output` column contains single words (`positive`/`negative`/`neutral`) and
not empty strings or reasoning text. **Do not promote this run.** `promote_labels.py` refuses
incomplete runs anyway.

Then run the full job and rebuild the exhibits:

```bash
make labels-jev exhibits
```

At the defaults this makes 100 firms × 200 runs × 2 conditions = **40,000 billed calls** (each
excerpt is several thousand tokens). Check the provider's pricing first. The run resumes from
`results_jev/` if it is interrupted, so just re-run the same command.

Outputs:

- `results_jev/`: one CSV per firm (raw labels), plus `jev_*_sentiment_regressions.csv` and a
  quick-look plot one level up;
- `data/protocol_results/protocol_results_jev_sentiment/`: the promoted labels;
- `figures/jev_tstat_distribution.pdf`: the t-statistic distribution, comparable to Figure 3 of the paper.

## 10. Commit and share

```bash
git add src/llm_randomness/providers/jev.py scripts/run_protocol_jev.py \
        scripts/reconstruct_jev_plot.py scripts/protocol_data.py scripts/promote_labels.py \
        Makefile .gitignore .env.example tests/test_providers.py \
        data/protocol_results/protocol_results_jev_sentiment figures/jev_tstat_distribution.pdf
git commit -m "Add jev to the sentiment protocol"
git push -u origin add-jev
gh pr create --repo floswald/llm-randomness   # optional: open a PR against the original repo
```

**What to report** (following the paper's checklist): the exact model ID and its version or date,
the provider and endpoint, the date of the run, the temperature conditions, whether reasoning was on
or off, `max_tokens`, how unparseable answers were coded, and the number of runs per firm.
