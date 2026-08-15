from llm_randomness.papers.fetch import journals_in_scope


def _names(scope):
    return {j["journal"].strip().lower() for j in journals_in_scope(scope)}


def test_scope_counts_match_readme_table():
    # data/journals.xlsx is shipped and static, so these counts are exact, not just >=.
    assert len(journals_in_scope("ft50")) == 50
    assert len(journals_in_scope("4*")) == 47
    assert len(journals_in_scope("4")) == 145
    assert len(journals_in_scope("3")) == 468
    assert len(journals_in_scope("1")) == 1822


def test_scope_is_cumulative():
    # "4" means AJG 4* and 4, so every "4*" journal must also be in "4", and every
    # tighter scope must be a subset of every looser one.
    assert _names("4*") <= _names("4")
    assert _names("4") <= _names("3")
    assert _names("3") <= _names("1")


def test_ft50_not_necessarily_subset_of_ajg_ranks():
    # ft50 is a separate flag, not an AJG rank -- just confirm it resolves to a
    # non-empty, distinct set rather than assuming a subset relationship.
    assert len(_names("ft50")) > 0


def test_invalid_scope_raises():
    import pytest
    with pytest.raises(ValueError):
        journals_in_scope("not-a-real-scope")
