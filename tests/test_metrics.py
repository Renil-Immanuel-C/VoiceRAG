import math

import pytest

from voicerag.metrics import hit_at_k, keyword_correct, mean, percentile, recall_at_k, reciprocal_rank

RANKED = [("a.pdf", 5), ("a.pdf", 5), ("a.pdf", 9), ("b.pdf", 1)]


def test_hit_at_k():
    assert hit_at_k(RANKED, {("a.pdf", 9)}, 2) == 0.0
    assert hit_at_k(RANKED, {("a.pdf", 9)}, 3) == 1.0
    assert hit_at_k([], {("a.pdf", 9)}, 5) == 0.0


def test_recall_counts_distinct_relevant_pages_only():
    rel = {("a.pdf", 5), ("a.pdf", 9), ("a.pdf", 12)}
    assert recall_at_k(RANKED, rel, 2) == pytest.approx(1 / 3)  # page 5 twice still counts once
    assert recall_at_k(RANKED, rel, 3) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, rel, 10) == pytest.approx(2 / 3)  # page 12 never retrieved


def test_recall_requires_relevant_pages():
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 3)


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {("a.pdf", 5)}) == 1.0
    assert reciprocal_rank(RANKED, {("a.pdf", 9)}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {("z.pdf", 1)}) == 0.0


def test_same_page_number_in_other_document_is_not_a_hit():
    assert hit_at_k(RANKED, {("b.pdf", 5)}, 4) == 0.0


def test_keyword_correct_all_groups_needed_any_alternative_ok():
    groups = [["aleatoric"], ["epistemic", "knowledge-based"]]
    assert keyword_correct("Aleatoric and Epistemic uncertainty [1].", groups)
    assert keyword_correct("aleatoric and knowledge-based", groups)
    assert not keyword_correct("only aleatoric is described", groups)
    assert keyword_correct("anything", [])


def test_percentile_nearest_rank():
    v = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(v, 50) == 5 and percentile(v, 95) == 10 and percentile(v, 0) == 1
    with pytest.raises(ValueError):
        percentile([], 50)


def test_mean():
    assert mean([1, 2, 3]) == 2 and math.isnan(mean([]))


def test_keyword_correct_ignores_typographic_hyphens_and_spaces():
    assert keyword_correct("a proof\u2011of\u2011concept [1]", [["proof-of-concept"]])
    assert keyword_correct("about 80\u202f% accuracy", [["80%"]])
    assert keyword_correct("up to a 7\u00d7 improvement", [["7x"]])
    assert not keyword_correct("about 60\u202f% accuracy", [["80%"]])
