"""Privacy wording stays accurate: the app adds no tracker of its own, and nothing promises that its host has none."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Files that make claims to a visitor or a reader. The history files are included: they may describe a claim, never make one.
CLAIM_FILES = [ROOT / "app.py", *sorted((ROOT / "app_pages").glob("*.py")), ROOT / "src" / "voicerag" / "about.py",
               ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "CHANGELOG.md", ROOT / "PATCH_NOTES.md"]

# Code that runs in the visitor's browser or on the server. None of it may name an analytics, advertising or tracking service.
CODE_FILES = [ROOT / "app.py", *sorted((ROOT / "app_pages").glob("*.py")), *sorted((ROOT / "src" / "voicerag").glob("*.py")),
              *sorted((ROOT / "ui").glob("*.js")), *sorted((ROOT / "ui").glob("*.css")), *sorted((ROOT / "ui").glob("*.html")),
              *sorted((ROOT / "scripts").glob("*.py")), ROOT / ".streamlit" / "config.toml", ROOT / "requirements.txt"]
TRACKING_SERVICES = re.compile(
    r"(?i)google-analytics|googletagmanager|gtag\(|doubleclick|heapanalytics|heap-api|cdn\.segment|segment\.io|fivetran|mixpanel|amplitude\.com"
    r"|hotjar|posthog|plausible\.io|clarity\.ms|datadoghq|sentry\.io|fbq\(|connect\.facebook|\bplausible\(|matomo")

# An absolute claim about tracking. Allowed only in a sentence that limits it to the app itself ("of its own", "VoiceRAG's own code").
ABSOLUTE = re.compile(
    r"(?i)\b(?:no|zero|without(?:\s+any)?)\s+(?:analytics|tracking|telemetry|trackers?)\b"
    r"|\b(?:never|not|isn't|aren't|un)\s?tracked\b|\btracking[- ]free\b|\b(?:analytics|telemetry)[- ]free\b|\b100%\s+private\b")


def unlimited_claims(text: str) -> list[str]:
    """Sentences that make an absolute claim without saying whose tracking they mean."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip()[:120] for s in sentences if ABSOLUTE.search(s) and not re.search(r"\bown\b", s, re.I)]


def test_no_document_or_page_makes_an_absolute_tracking_claim():
    for path in CLAIM_FILES:
        assert not unlimited_claims(path.read_text(encoding="utf-8")), f"{path.relative_to(ROOT)}: {unlimited_claims(path.read_text(encoding='utf-8'))}"


def test_the_claim_check_catches_what_it_is_meant_to_catch():
    for bad in ("No analytics, no tracking and no account.", "There is no telemetry.", "Zero tracking.", "Nothing is tracked, 100% private.",
                "The app is tracking-free.", "Works without any analytics.", "Your data is never tracked."):
        assert unlimited_claims(bad), bad
    for good in ("VoiceRAG adds no analytics, advertising trackers or accounts of its own.", "No account or trackers of its own.",
                 "VoiceRAG's own code contains no analytics service.", "The host may collect its own usage data.",
                 "The browser keeps today's question count."):
        assert not unlimited_claims(good), good


def test_the_repository_names_no_analytics_or_tracking_service():
    for path in CODE_FILES:
        found = TRACKING_SERVICES.findall(path.read_text(encoding="utf-8"))
        assert not found, f"{path.relative_to(ROOT)} names {found}"


def test_the_tracking_service_check_catches_a_real_one():
    for bad in ("https://www.google-analytics.com/collect", "gtag('config', 'x')", "https://cdn.segment.com/analytics.js",
                "import sentry.io", "https://webhooks.fivetran.com/x"):
        assert TRACKING_SERVICES.search(bad), bad
    assert not TRACKING_SERVICES.search("heapq.heappush(queue, item)")


def test_our_own_switches_for_usage_statistics_stay_off():
    assert re.search(r"(?m)^gatherUsageStats\s*=\s*false\s*$", (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert "anonymized_telemetry=False" in (ROOT / "src" / "voicerag" / "vector_store.py").read_text(encoding="utf-8")


def test_security_notes_say_the_host_may_collect_data_and_promise_nothing_about_it():
    text = (ROOT / "docs" / "SECURITY.md").read_text(encoding="utf-8")
    assert "Streamlit Community Cloud" in text and "may collect operational, diagnostic or usage information" in text
    assert "does not necessarily switch off every request" in text
    assert "has **not** been verified" in text and "does not promise that a hosted deployment is free of tracking or telemetry" in text
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "may collect its own operational and usage data" in readme
