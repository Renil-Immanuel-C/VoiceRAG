# Release process

How a change gets from the working folder into the history. Git is the source control; the three files at the top of the repository
record the story: [`VERSION`](../VERSION) (the number), [`CHANGELOG.md`](../CHANGELOG.md) (what changed, per version) and
[`PATCH_NOTES.md`](../PATCH_NOTES.md) (why, and how it was checked).

## Steps

1. **Inspect the Git state.** `git status`, `git log --oneline -5`, `git diff --stat`. Know what is already changed before you start.
2. **Decide what the change is.** One purpose per patch. Unrelated work goes into another patch.
3. **Implement and test.** `pytest` must pass without any test being weakened, skipped or deleted to get there. Run the browser checks that touch what you changed. Say in the notes which tests used simulated services and which used the real ones.
4. **Review security and privacy.** Ask: does a new request leave the app, and what does it carry? Is anything stored? Is there a new input to validate? Does a limit still hold? Update `docs/SECURITY.md` when the answer changes.
5. **Update `CHANGELOG.md`.** Add lines under `[Unreleased]`, in *Added*, *Changed*, *Fixed*, *Security* or *Documentation*. Describe the change to the software, in plain words.
6. **Update `PATCH_NOTES.md`.** Add an entry with the next `PN-nnn` identifier: reason, what it touched, what users see, backend changes, security, tests, known limitations.
7. **Update `VERSION` when releasing** (see below). Move the `[Unreleased]` lines under a new heading `## [x.y.z] — YYYY-MM-DD` and leave an empty `[Unreleased]` above it. `pyproject.toml` and the package read `VERSION`; do not write the number anywhere else.
8. **Review the whole diff.** `git diff` and `git status`, file by file. Look for anything that should not be there: keys, `.env`, uploaded documents, recordings, logs, screenshots with real content, temporary files. Run the secret scan.
9. **Ask for explicit approval.** Show the diff summary and the exact commands. Nothing is committed, pushed, tagged or deployed before the owner says so.
10. **Commit only after approval.** One commit per patch where practical, with the owner's own Git identity, a message that says what and why, and no change to earlier commits (no amend, no rebase, no force-push). Tag the release only when asked: `git tag -a vX.Y.Z -m "VoiceRAG X.Y.Z"`.

`tests/test_version.py` fails when `VERSION`, `pyproject.toml`, the latest released heading in `CHANGELOG.md` and the newest entry in
`PATCH_NOTES.md` disagree, and when either history file contains something that looks like a key or a token.

## Choosing the version

Semantic Versioning, `MAJOR.MINOR.PATCH`:

| Change | Raises | Examples here |
|---|---|---|
| Incompatible: a setting is renamed or removed, a change that makes an existing deployment stop working | MAJOR | renaming `VOICERAG_MIN_SCORE`, dropping a secret the app needs |
| A backward-compatible feature | MINOR | a new page or mode, a new optional setting |
| A backward-compatible fix | PATCH | a wording or layout defect, a validation bug |

While the number starts with `0` the project is in initial development and anything may change. **1.0.0** is reserved for the first
version that has been deployed publicly and meets the criteria in "Demo and production" in [`DEPLOYMENT.md`](DEPLOYMENT.md): replaced
keys, Zero Data Retention checked in the Groq console, a check on a real phone, and a decision about the in-memory limits. Until then
releases are `0.MINOR.PATCH`.

## What never goes into the history

`CHANGELOG.md`, `PATCH_NOTES.md`, commit messages and release notes describe technical changes, not use. They never contain:

- API keys, tokens, passwords, session identifiers, cookies, or URLs that carry credentials
- text from uploaded documents, questions, conversations, recordings or transcripts
- personal information
- values of environment variables that hold secrets, or raw requests and responses from a provider

Write "validated the spoken turn before sending it", not an example of a turn. Use placeholders (`GROQ_API_KEY=`) when a setting must be named.

## If the app shows its version

Show only safe information: the version number, the release date, and general notes (features, fixes, security improvements). Never
show deployment details, hostnames, paths, usage numbers or anything from the logs.
