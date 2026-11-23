from llm_randomness.papers.fetch import load_journals


def test_journal_count_matches_readme():
    # data/journals.xlsx is shipped and static: the 145 journals rated 4* or 4 in the AJG 2024.
    assert len(load_journals()) == 145


def test_journal_names_unique_and_nonempty():
    names = [j["journal"].strip().lower() for j in load_journals()]
    assert all(names)
    assert len(set(names)) == len(names)
