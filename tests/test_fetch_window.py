"""The OpenAlex date window is fixed, and a workbook is never resumed with another one."""
import pandas as pd
import pytest

from llm_randomness.papers import fetch as F


def test_end_date_is_fixed():
    assert F.START == "2020-01-01"
    assert F.END == "2026-10-31"


def test_resume_with_other_window_is_refused(tmp_path, monkeypatch):
    wb = tmp_path / "llm_mentions.xlsx"
    with pd.ExcelWriter(wb, engine="openpyxl") as xw:
        pd.DataFrame({"key": ["start_date", "end_date", "fetched_on"],
                      "value": ["2020-01-01", "2026-12-31", "2026-11-23"]}).to_excel(
            xw, sheet_name="query", index=False)
    monkeypatch.setattr(F, "_get", lambda *a, **k: pytest.fail("must not call OpenAlex"))
    with pytest.raises(ValueError, match="2026-12-31"):
        F.fetch_workbook(wb)
