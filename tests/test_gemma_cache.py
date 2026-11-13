from unittest.mock import MagicMock, patch

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from llm_randomness.providers.gemma_cache import CachedGemmaSession


class _FakeCacheLayer:
    """Minimal stand-in for an mlx_vlm KVCache/RotatingKVCache layer -- needs a real
    classmethod (not a MagicMock attribute) since _fresh_cache() calls
    `cls.from_state(...)` on the snapshotted type."""

    def __init__(self, state, meta_state):
        self.state = state
        self.meta_state = meta_state

    @classmethod
    def from_state(cls, state, meta_state):
        return cls(state, meta_state)


def _fake_model(eos_token_id=999):
    model = MagicMock()
    model.config.eos_token_id = eos_token_id
    model.language_model.make_cache.return_value = [
        _FakeCacheLayer((mx.array([1.0, 2.0]),), ("layer0",)),
    ]
    return model


def _fake_processor():
    processor = MagicMock()
    processor.tokenizer.decode.side_effect = lambda tokens: " ".join(str(t) for t in tokens)
    return processor


def _patched_mlx_vlm_calls(prepare_return=None, generate_step_return=None):
    prepare_return = prepare_return or {
        "input_ids": mx.array([[1, 2, 3, 4, 5]]),
        "attention_mask": mx.array([[1, 1, 1, 1, 1]]),
    }
    return (
        patch("llm_randomness.providers.gemma_cache.apply_chat_template", return_value="templated"),
        patch("llm_randomness.providers.gemma_cache.prepare_inputs", return_value=prepare_return),
        patch("llm_randomness.providers.gemma_cache.generate_step",
              return_value=iter(generate_step_return or [])),
    )


def test_init_prefills_once_with_max_tokens_zero_and_snapshots_cache():
    model, processor = _fake_model(), _fake_processor()
    p1, p2, p3 = _patched_mlx_vlm_calls()
    with p1 as mock_template, p2 as mock_prepare, p3 as mock_gen_step:
        session = CachedGemmaSession(model, processor, "classify this excerpt")

    mock_template.assert_called_once()
    assert mock_template.call_args.kwargs["prompt"] == "classify this excerpt"
    mock_prepare.assert_called_once()
    mock_gen_step.assert_called_once()
    assert mock_gen_step.call_args.kwargs["max_tokens"] == 0  # prefill, not generation

    # last input id becomes the seed token for generate(); the rest is the checkpoint
    assert session._seed_token == 5
    assert len(session._snapshot) == 1
    assert session._snapshot[0][0] is _FakeCacheLayer


def test_init_uses_add_special_tokens_false():
    """Gemma's chat template already includes the special tokens; double-adding them
    would shift the prefill off by one token from what generate() later assumes."""
    model, processor = _fake_model(), _fake_processor()
    p1, p2, p3 = _patched_mlx_vlm_calls()
    with p1, p2 as mock_prepare, p3:
        CachedGemmaSession(model, processor, "x")
    assert mock_prepare.call_args.kwargs["add_special_tokens"] is False


def test_generate_stops_at_eos_and_excludes_it_from_output():
    model, processor = _fake_model(eos_token_id=99), _fake_processor()
    p1, p2, p3 = _patched_mlx_vlm_calls()
    with p1, p2, p3:
        session = CachedGemmaSession(model, processor, "x")

    # generate() drives its own generate_step call; tokens 1,2,3 then EOS(99)
    _, _, gen_patch = _patched_mlx_vlm_calls(
        generate_step_return=[(1, None), (2, None), (3, None), (99, None)]
    )
    with gen_patch as mock_gen_step:
        output = session.generate(max_tokens=10, temperature=0.0)

    assert output == "1 2 3"  # EOS excluded, decode() sees only content tokens
    assert mock_gen_step.call_args.kwargs["temperature"] == 0.0
    assert mock_gen_step.call_args.kwargs["max_tokens"] == 10


def test_fresh_cache_deep_copies_snapshot_arrays():
    """_fresh_cache() must not hand back the same array objects on repeated calls --
    RotatingKVCache writes its cache in place, so reusing the snapshot's arrays
    directly would corrupt them after the first generate() call (silent, and only
    visible on longer generations -- see the module docstring)."""
    model, processor = _fake_model(), _fake_processor()
    p1, p2, p3 = _patched_mlx_vlm_calls()
    with p1, p2, p3:
        session = CachedGemmaSession(model, processor, "x")

    cache_a = session._fresh_cache()
    cache_b = session._fresh_cache()
    # different Python objects each time, not the same array reused
    assert cache_a[0].state is not cache_b[0].state
    assert cache_a[0].state is not session._snapshot[0][1]


@pytest.mark.mlx
def test_generate_reuses_prefill_across_repeated_calls():
    """Requires real MLX weights -- see notebooks/run_protocol_gemma.ipynb setup section
    for the pinned model/revision. Not runnable in this environment/CI."""
    pytest.skip("needs a real loaded Gemma model + processor; not available in CI")


@pytest.mark.mlx
def test_sentiment_can_reach_positive_not_a_sampler_bug():
    """data/gemma_200runs_2temps_combined.csv (100 firms x 200 runs x 2 temperatures =
    40,000 real calls) contains zero "positive" outputs -- only "neutral" and
    "negative", at both temperature=0.0 and temperature=1.5. That looked like a
    decoding/sampler bug (temperature not reaching generate_step, or a broken
    sampler collapsing everything to one class) and was investigated as such.

    It isn't. Run the exact same prompt-building and CachedGemmaSession.generate()
    path used by run_all() against a synthetic excerpt that is unambiguously
    positive: the model answers "positive" every time, at temperature=0.0 (greedy)
    and across repeated temperature=1.5 samples. The sampler and decoding path work
    correctly; "positive" simply never occurs across real Item 1 / Item 1A 10-K
    excerpts for this model, plausibly because that text is legally hedged/
    risk-averse language companies deliberately avoid framing as promotional.
    """
    from huggingface_hub import snapshot_download
    from mlx_vlm import load

    from llm_randomness.providers import gemma as gm
    from llm_randomness.providers.gemma_cache import CachedGemmaSession

    positive_excerpt = (
        "Item 1. Business\n"
        "Our company delivered record revenue growth of 45% this year, driven by "
        "strong demand across all segments. We are the clear market leader, with "
        "industry-leading margins, a fortress balance sheet, and an exceptional "
        "track record of innovation. Customer satisfaction scores reached "
        "all-time highs and employee engagement has never been stronger. We are "
        "highly optimistic about our continued growth trajectory and believe our "
        "best days are ahead of us.\n\n"
        "Item 1A. Risk Factors\n"
        "We face no material risks at this time; our business is exceptionally "
        "well positioned for continued success.\n"
    )
    prompt = gm.build_prompt(positive_excerpt, "sentiment")

    local_path = snapshot_download(gm.GEMMA_REPO, revision=gm.GEMMA_REVISION)
    model, processor = load(local_path)
    session = CachedGemmaSession(model, processor, prompt)

    assert session.generate(10, 0.0).strip().lower() == "positive"

    samples = {session.generate(10, 1.5).strip().lower() for _ in range(20)}
    assert samples == {"positive"}
