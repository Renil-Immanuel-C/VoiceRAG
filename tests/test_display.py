from voicerag.display import answer_markdown, escape_markdown, plural, shorten_middle


def test_short_names_untouched():
    assert shorten_middle("report.pdf", 30) == "report.pdf"


def test_long_name_keeps_extension_and_respects_limit():
    name = "a_very_long_report_name_for_the_annual_review_2024_final_v3.pdf"
    out = shorten_middle(name, 30)
    assert len(out) <= 30 and out.endswith(".pdf") and out.startswith("a_very") and "…" in out


def test_worst_case_names():
    assert len(shorten_middle("x" * 300 + ".pdf", 30)) <= 30
    assert len(shorten_middle("日本語の非常に長い文書名" * 10 + ".pdf", 30)) <= 30
    assert shorten_middle("noextension" * 10, 20).count("…") == 1
    assert shorten_middle(".pdf" * 20, 12)  # never empty or raising


def test_escape_markdown_makes_text_literal():
    assert escape_markdown("cost is $5 to $10 and *bold* #1 [x](y)") == (
        r"cost is \$5 to \$10 and \*bold\* \#1 \[x\](y)"
    )
    assert escape_markdown("plain words.") == "plain words."


def test_answer_markdown_only_neutralises_dollars():
    assert answer_markdown("**Bold** costs $5") == r"**Bold** costs \$5"


def test_plural():
    assert plural(1, "document") == "1 document" and plural(0, "document") == "0 documents"
    assert plural(2, "chunk") == "2 chunks"


def test_citation_markers_become_badges_but_links_and_dollars_are_safe():
    from voicerag.display import answer_markdown

    assert answer_markdown("Uses 3 layers [1][2].") == "Uses 3 layers :blue-badge[1]:blue-badge[2]."
    assert answer_markdown("[1](http://x.test) costs $5") == r"[1](http://x.test) costs \$5"


def test_match_strength_bands():
    from voicerag.display import match_strength

    assert match_strength(0.74) == "Strong match"
    assert match_strength(0.62) == "Good match"
    assert match_strength(0.50) == "Weak match"


def test_match_color_follows_strength():
    from voicerag.display import match_color

    assert [match_color(s) for s in (0.8, 0.65, 0.5)] == ["green", "violet", "orange"]
