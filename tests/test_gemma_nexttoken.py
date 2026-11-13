"""Unit tests for the next-token figure module.

Everything here except the `mlx` marked test runs with no weights and no
network: the model is a MagicMock returning a known logits array, so the
arithmetic (softmax, BOS handling, top-k ordering) is checked exactly.
"""
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from llm_randomness.providers import gemma_nexttoken as nt

ROOT = Path(__file__).resolve().parent.parent

BOS_ID = 2
VOCAB = {BOS_ID: "<bos>", 10: "The", 11: " cat", 12: " sat", 20: " down", 21: " up", 22: " here"}


def _fake_processor(input_ids):
    """Processor whose tokenizer returns `input_ids` for any text and decodes via VOCAB."""
    processor = MagicMock()
    processor.tokenizer.return_value = {"input_ids": list(input_ids)}
    processor.tokenizer.decode.side_effect = lambda ids: "".join(
        VOCAB.get(int(i), f"<{int(i)}>") for i in ids)
    processor.tokenizer.bos_token_id = BOS_ID
    return processor


def _fake_model(logits):
    """Model whose language_model(...) returns an object with .logits, as mlx_vlm's
    LanguageModelOutput does."""
    model = MagicMock()
    model.language_model.return_value = MagicMock(logits=mx.array(logits))
    return model


def _logits(rows):
    return [rows]  # batch dimension


def test_token_probs_returns_one_normalised_row_per_token():
    """The tokenizer emits no BOS, so token_probs prepends one and the model sees
    4 positions -- the BOS row is then dropped, leaving one row per real token."""
    ids = [10, 11, 12]
    model = _fake_model(_logits([[9.0, 0.0, 0.0, 0.0], [0.0, 1.0, 2.0, 3.0],
                                 [3.0, 2.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))
    tokens, out_ids, probs = nt.token_probs(model, _fake_processor(ids), "The cat sat")

    assert model.language_model.call_args.args[0].tolist() == [[BOS_ID] + ids]
    assert out_ids == ids
    assert tokens == ["The", "cat", "sat"]          # decoded and stripped
    assert probs.shape == (3, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[2], 0.25)              # uniform logits -> uniform probs
    assert probs[0].argmax() == 3 and probs[1].argmax() == 0


def test_token_probs_drops_a_bos_the_tokenizer_supplied_itself():
    """A tokenizer that already adds BOS must not get a second one prepended."""
    ids = [BOS_ID, 10, 11]
    processor = _fake_processor(ids)
    model = _fake_model(_logits([[9.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    tokens, out_ids, probs = nt.token_probs(model, processor, "The cat")

    assert model.language_model.call_args.args[0].tolist() == [ids]   # not doubled
    assert out_ids == [10, 11]
    assert tokens == ["The", "cat"]
    assert probs.shape == (2, 3)
    assert probs[0].argmax() == 1                   # the BOS row, argmax 0, is gone


def test_token_probs_leaves_ids_alone_when_the_tokenizer_has_no_bos():
    ids = [10, 11]
    processor = _fake_processor(ids)
    processor.tokenizer.bos_token_id = None
    model = _fake_model(_logits([[1.0, 0.0], [0.0, 1.0]]))
    _, out_ids, probs = nt.token_probs(model, processor, "The cat")

    assert out_ids == ids and probs.shape == (2, 2)


def test_token_probs_does_not_apply_the_chat_template():
    """The raw text goes to the tokenizer verbatim -- templating would change both
    the tokenization shown in the figure and the distribution measured."""
    processor = _fake_processor([10])
    model = _fake_model(_logits([[1.0, 0.0], [0.0, 1.0]]))
    nt.token_probs(model, processor, "The")

    processor.tokenizer.assert_called_once_with("The")


def test_chat_mode_templates_the_text_before_tokenizing(monkeypatch):
    """chat=True is the opposite decision from the default, and the only thing that
    changes is what reaches the tokenizer."""
    processor = _fake_processor([BOS_ID, 10, 11])
    model = _fake_model(_logits([[9.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))

    import mlx_vlm.prompt_utils as prompt_utils
    monkeypatch.setattr(prompt_utils, "apply_chat_template",
                        lambda processor, config, prompt: f"<start>{prompt}<end>")

    nt.token_probs(model, processor, "The cat", chat=True)

    processor.tokenizer.assert_called_once_with("<start>The cat<end>")
    # The template supplies its own BOS -- found, not added a second time.
    assert model.language_model.call_args.args[0].tolist() == [[BOS_ID, 10, 11]]


def test_top_k_is_ordered_best_first_and_carries_ids():
    probs_row = np.zeros(23)
    probs_row[20], probs_row[21], probs_row[22] = 0.5, 0.3, 0.2
    result = nt.top_k(probs_row, _fake_processor([]), k=3)

    assert [tok for tok, _, _ in result] == [" down", " up", " here"]
    assert [i for _, i, _ in result] == [20, 21, 22]
    assert [round(p, 3) for _, _, p in result] == [0.5, 0.3, 0.2]


def test_top_k_defaults_to_five_entries():
    assert len(nt.top_k(np.linspace(0, 1, 50), _fake_processor([]))) == 5


def test_format_top_k_lists_token_id_and_probability():
    out = nt.format_top_k("The cat", [(" sat", 12, 0.5), (" down", 20, 0.25)])

    assert "'The cat' -> top 2 next tokens:" in out
    assert "1. ' sat'" in out and "(id 12)" in out and "p = 0.5000" in out
    assert "2. ' down'" in out and "(id 20)" in out


def test_plot_figure_writes_a_file(tmp_path):
    tokens, ids = ["The", "cat"], [10, 11]
    probs = np.tile(np.linspace(0.01, 0.02, 8), (2, 1))
    out = nt.plot_figure(tokens, ids, probs, [(" sat", 12, 0.5)], tmp_path / "sub" / "fig.png")

    assert out.exists() and out.stat().st_size > 0   # parent dir created too


def test_sentence_argument_prints_predictions_without_importing_matplotlib():
    """The print-only path must not pay for matplotlib. Run in a subprocess with the
    model layer stubbed out, so this needs neither weights nor a plot backend."""
    stub = f"""
import sys, types
from unittest.mock import MagicMock
sys.path.insert(0, {str(ROOT / "src")!r})
sys.argv = ["next_token_figure.py", "The cat"]

import mlx.core as mx
from llm_randomness.providers import gemma_nexttoken as nt

processor = MagicMock()
processor.tokenizer.return_value = {{"input_ids": [10, 11]}}
processor.tokenizer.decode.side_effect = lambda ids: "tok%d" % int(ids[0])
processor.tokenizer.bos_token_id = {BOS_ID}
model = MagicMock()
model.language_model.return_value = MagicMock(
    logits=mx.array([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]]))  # 3 rows: BOS + 2 tokens
nt.load_gemma = lambda *a, **k: (model, processor)

sys.path.insert(0, {str(ROOT / "scripts")!r})
import next_token_figure
next_token_figure.main()
print("matplotlib_imported:", "matplotlib" in sys.modules)
"""
    r = subprocess.run([sys.executable, "-c", stub], capture_output=True, text=True)

    assert r.returncode == 0, r.stderr
    assert "'The cat' -> top 2 next tokens:" in r.stdout
    assert "matplotlib_imported: False" in r.stdout
    assert "Saved figure" not in r.stdout


@pytest.mark.mlx
def test_real_gemma_continues_the_default_sentence_sensibly():
    """End-to-end against the pinned 4-bit weights. Asserted on an intermediate row
    ("Maynard" -> " Keynes") rather than the final one: the continuation of the last
    row is a genuinely open choice, whereas completing a name is not."""
    model, processor = nt.load_gemma()
    tokens, ids, probs = nt.token_probs(model, processor, nt.DEFAULT_TEXT)

    assert tokens == ["John", "Maynard", "Keynes", "lived"]
    assert probs.shape[0] == 4
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    after_maynard = nt.top_k(probs[1], processor, k=1)[0]
    assert after_maynard[0].strip() == "Keynes"

    top = nt.top_k(probs[-1], processor)
    assert len(top) == 5
    assert top[0][2] == max(p for _, _, p in top)   # ordered, but not asserted on: the
                                                    # last position is an open choice
