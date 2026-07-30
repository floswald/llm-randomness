import pytest

pytest.importorskip("mlx_vlm")

from llm_randomness.providers.gemma_cache import CachedGemmaSession


def test_session_construction_stores_prompt_and_fresh_cache_state():
    session = CachedGemmaSession(model="not-a-real-model", processor="not-a-real-processor", prompt="hello")
    assert session.prompt == "hello"
    assert session.prompt_cache_state.cache is None
    assert session.prompt_cache_state.token_ids is None


@pytest.mark.mlx
def test_generate_reuses_prefill_across_repeated_calls():
    """Requires real MLX weights -- see notebooks/run_protocol_gemma.ipynb setup section
    for the pinned model/revision. Not runnable in this environment/CI."""
    pytest.skip("needs a real loaded Gemma model + processor; not available in CI")
