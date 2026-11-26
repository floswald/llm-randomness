"""The .env loader in llm_randomness/__init__.py."""
import llm_randomness


def test_load_env_sets_missing_and_keeps_shell_values(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "\n"
        "LR_TEST_PLAIN=abc\n"
        "export LR_TEST_EXPORTED=def\n"
        'LR_TEST_QUOTED="g h"\n'
        "LR_TEST_EMPTY=\n"
        "LR_TEST_SHELL=from-file\n"
    )
    for k in ["LR_TEST_PLAIN", "LR_TEST_EXPORTED", "LR_TEST_QUOTED", "LR_TEST_EMPTY"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LR_TEST_SHELL", "from-shell")

    llm_randomness.load_env(env)

    import os
    assert os.environ["LR_TEST_PLAIN"] == "abc"
    assert os.environ["LR_TEST_EXPORTED"] == "def"
    assert os.environ["LR_TEST_QUOTED"] == "g h"
    assert "LR_TEST_EMPTY" not in os.environ
    assert os.environ["LR_TEST_SHELL"] == "from-shell"
    for k in ["LR_TEST_PLAIN", "LR_TEST_EXPORTED", "LR_TEST_QUOTED"]:
        monkeypatch.delenv(k)


def test_missing_env_file_is_ignored(tmp_path):
    llm_randomness.load_env(tmp_path / "nope.env")
