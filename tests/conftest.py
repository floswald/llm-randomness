import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "network: hits a live network service (OpenAlex, SEC EDGAR, Yahoo Finance)")
    config.addinivalue_line("markers", "paid_api: makes billed calls to a commercial LLM provider")
    config.addinivalue_line("markers", "mlx: requires Apple Silicon + MLX + local Gemma weights")


def pytest_collection_modifyitems(config, items):
    if config.getoption("-m"):
        return  # user explicitly picked markers; don't override
    skip = pytest.mark.skip(reason="deselected by default -- run with e.g. `pytest -m network` to include")
    for item in items:
        if any(m in item.keywords for m in ("network", "paid_api", "mlx")):
            item.add_marker(skip)
