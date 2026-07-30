from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mlx_vlm")

from llm_randomness.providers.gemma_cache import CachedGemmaSession


def test_session_construction_templates_prompt_and_stores_fresh_cache_state():
    """apply_chat_template() needs real processor/model.config internals to run for
    real, so it's mocked here -- this test only checks CachedGemmaSession's own
    wiring (that it calls the template with the right arguments and stores the
    result), not the template logic itself, which lives in mlx_vlm."""
    fake_model = SimpleNamespace(config="fake-config")
    with patch("llm_randomness.providers.gemma_cache.apply_chat_template",
               return_value="templated: hello") as mock_template:
        session = CachedGemmaSession(model=fake_model, processor="not-a-real-processor", prompt="hello")

    mock_template.assert_called_once_with("not-a-real-processor", "fake-config", "hello", num_images=0)
    assert session.prompt == "templated: hello"
    assert session.prompt_cache_state.cache is None
    assert session.prompt_cache_state.token_ids is None


@pytest.mark.mlx
def test_generate_reuses_prefill_across_repeated_calls():
    """Requires real MLX weights -- see notebooks/run_protocol_gemma.ipynb setup section
    for the pinned model/revision. Not runnable in this environment/CI."""
    pytest.skip("needs a real loaded Gemma model + processor; not available in CI")
