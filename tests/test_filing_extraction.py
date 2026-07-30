from llm_randomness.filings.extract_item1a import (
    extract_one,
    find_section_start,
    is_cross_reference,
    is_toc_like,
)
from llm_randomness.filings.extract_item1_item1a import (
    find_item1_start,
    is_running_header,
    is_toc_like_item1,
)


def _filing(risk_factors_len=7000):
    prose = "The following risk factors should be considered. " + "x" * risk_factors_len
    return (
        "cover page text\n"
        "See Item 1A for a discussion of risk factors affecting us.\n"
        # genuine TOC row: Item 1A immediately followed by Item 1B, just page numbers apart
        "Item 1A\nRisk Factors\n45\nItem 1B\nUnresolved Staff Comments\n46\n"
        "Item 1A. Risk Factors\n" + prose + "\n"
        "Item 1B. Unresolved Staff Comments\nnothing here\n"
    )


def test_is_cross_reference_detects_refer_to_phrase():
    text = "Please refer to Item 1A for details."
    pos = text.index("Item 1A")
    assert is_cross_reference(text, pos) is True


def test_is_cross_reference_false_for_bare_heading():
    text = "Item 1A. Risk Factors\nThe following..."
    pos = text.index("Item 1A")
    assert is_cross_reference(text, pos) is False


def test_is_toc_like_true_when_next_item1b_is_close():
    text = "Item 1A\nsome text\nItem 1B"
    end = text.index("Item 1A") + len("Item 1A")
    assert is_toc_like(text, end) is True


def test_is_toc_like_false_when_item1b_is_far():
    text = "Item 1A\n" + ("filler " * 200) + "Item 1B"
    end = text.index("Item 1A") + len("Item 1A")
    assert is_toc_like(text, end) is False


def test_find_section_start_skips_crossref_and_toc_lands_on_real_heading():
    text = _filing()
    sel = find_section_start(text)
    assert sel["status"] == "ok"
    real_heading_pos = text.rindex("Item 1A. Risk Factors")
    assert any(c["pos"] == real_heading_pos for c in sel["candidates"])


def test_extract_one_returns_the_real_section_not_the_crossref_or_toc():
    text = _filing()
    result = extract_one(text)
    assert result["status"] == "ok"
    assert result["excerpt"].startswith("Item 1A. Risk Factors")
    assert "The following risk factors should be considered" in result["excerpt"]


def test_extract_one_no_match():
    assert extract_one("nothing relevant in this document")["status"] == "no_match"


def test_extract_one_rejects_too_short_candidate():
    # A quoted cross-reference right before Item 1B, below MIN_SECTION_CHARS, with no
    # genuine heading anywhere else in the document.
    text = 'discussion quoting "Item 1A. Risk Factors." briefly.\nItem 1B. next section\n'
    result = extract_one(text)
    assert result["status"] in ("all_candidates_too_short", "no_clean_candidate")


def test_is_running_header_matches_page_repeat():
    text = "Item 1. Business\n42\nmore text follows"
    assert is_running_header(text, 0) is True


def test_is_running_header_false_for_real_heading():
    text = "Item 1. Business\nThe Company designs and manufactures..."
    assert is_running_header(text, 0) is False


def test_is_toc_like_item1_true_when_1a_immediately_follows():
    text = "Item 1\nBusiness\n5\nItem 1A\nRisk Factors\n6"
    end = text.index("Item 1") + len("Item 1")
    assert is_toc_like_item1(text, end) is True


def test_find_item1_start_lands_before_item1a():
    text = (
        "Item 1\nBusiness\n1\n"  # TOC row
        "Item 1. Business\n" + "y" * 600 + "\n"
        "Item 1A. Risk Factors\nrisk text here\n"
    )
    item1a_start = text.index("Item 1A. Risk Factors")
    result = find_item1_start(text, item1a_start)
    assert result["status"] == "ok"
    assert text[result["start"]:].startswith("Item 1. Business")
