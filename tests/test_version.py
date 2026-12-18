"""The version has one source (VERSION), and the patch history agrees with it and is safe to publish."""

import re
import tomllib
from pathlib import Path

import pytest

import voicerag

ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
HISTORY = [ROOT / "CHANGELOG.md", ROOT / "PATCH_NOTES.md", ROOT / "docs" / "RELEASE_PROCESS.md"]

# Things that must never appear in the patch history or in the example settings: keys, tokens, and values of secret settings.
SECRETS = [
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),  # Groq style
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),  # OpenAI style
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"\b[0-9a-f]{32}\b"),  # a Cloudflare account id, or a hash that identifies something private
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password|cookie|session[_-]?id)\b\s*[:=]\s*[\"']?[A-Za-z0-9_./+-]{12,}"),
    re.compile(r"https?://[^\s/@]+:[^\s/@]+@"),  # credentials inside a URL
    re.compile(r"[?&](key|token|api_key|access_token)=[^\s&]{8,}"),
]


def released_versions(changelog: str) -> list[str]:
    return re.findall(r"^## \[(\d+\.\d+\.\d+)\]", changelog, flags=re.M)


def test_version_is_one_semantic_version():
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert SEMVER.match(version), version
    assert voicerag.__version__ == version


def test_pyproject_reads_the_version_instead_of_repeating_it():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in project["project"]
    assert "version" in project["project"]["dynamic"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {"file": "VERSION"}


def test_changelog_names_the_current_version_first():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = released_versions(changelog)
    assert versions and versions[0] == voicerag.__version__
    assert "## [Unreleased]" in changelog
    assert changelog.index("## [Unreleased]") < changelog.index(f"## [{versions[0]}]")
    # newest first, and every version has a date
    order = [tuple(int(n) for n in v.split(".")) for v in versions]
    assert order == sorted(order, reverse=True)
    assert len(re.findall(r"^## \[\d+\.\d+\.\d+\] — \d{4}-\d{2}-\d{2}$", changelog, flags=re.M)) == len(versions)


def test_patch_notes_are_numbered_and_point_to_real_versions():
    notes = (ROOT / "PATCH_NOTES.md").read_text(encoding="utf-8")
    ids = [int(n) for n in re.findall(r"^## PN-(\d{3}) ", notes, flags=re.M)]
    assert ids and ids == sorted(set(ids), reverse=True), "identifiers must be unique and newest first"
    known = set(released_versions((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))) | {"Unreleased"}
    ships = re.findall(r"\*\*Ships in\*\* (\S+)", notes)
    assert len(ships) == len(ids)
    assert set(ships) <= known, set(ships) - known
    for field in ("Reason", "Affected", "User-visible", "Backend / infrastructure", "Security", "Tests", "Known limitations"):
        assert notes.count(f"**{field}:**") == len(ids), field


@pytest.mark.parametrize("path", HISTORY, ids=lambda p: p.name)
def test_patch_history_contains_no_secrets(path):
    text = path.read_text(encoding="utf-8")
    found = [p.pattern for p in SECRETS if p.search(text)]
    assert not found, found


def test_example_settings_hold_no_secret_values():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip().endswith(("_API_KEY", "_API_TOKEN")) or name.strip() == "CLOUDFLARE_ACCOUNT_ID":
            assert not value.strip(), f"{name} must stay empty in .env.example"


def test_secret_patterns_do_catch_a_leak():
    leaks = ["GROQ_API_KEY=gsk_" + "a" * 30, "token: " + "b" * 24, "Authorization: Bearer " + "c" * 30, "id " + "d" * 32,
             "https://user:pass@example.com/x", "https://example.com/?api_key=" + "e" * 12]
    for leak in leaks:
        assert any(p.search(leak) for p in SECRETS), leak
    assert not any(p.search("GROQ_API_KEY= is left empty; commit 5043c33") for p in SECRETS)
