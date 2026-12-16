# Security and privacy

## What leaves the app, and where it goes

| Data | Sent to | When |
|---|---|---|
| Text of every uploaded PDF, in passages | Cloudflare Workers AI | While indexing |
| Each question (after follow-up rewriting) | Cloudflare Workers AI | When searching; not for whole-document questions |
| Question, recent conversation, matching passages | Groq | When answering |
| Voice recording | Groq | Only after the visitor records and submits one |
| Answer text | The browser's speech engine | When read aloud. Some browsers use online voices run by the browser's maker |

PDF files themselves are never sent to a provider, only their text.

**Provider policies** (read on 2026-12-16; check them again before relying on them):
- Cloudflare: no retention of inputs or outputs, no training on them ([data usage](https://developers.cloudflare.com/workers-ai/platform/data-usage/)).
- Groq: inputs are not kept by default, but may be logged for up to 30 days to investigate errors or abuse. You can switch on Zero Data
  Retention in [Data Controls](https://console.groq.com/settings/data-controls), which is recommended before going public
  ([your data](https://console.groq.com/docs/your-data)). That page does not say whether data is used for training.

## What the app keeps

- Documents, passages and conversations exist only in server memory, separately for each browser session. They are deleted when the
  visitor removes them, presses Start over, or disconnects. A server that crashes loses them too.
- PDFs and recordings are processed from memory. The app writes neither to disk.
- Logs contain counts and error types, not file names, questions, document text, keys or provider messages.
- The hosting platform and the browser are outside the app's control and have their own logs.

## Protections

| Risk | Protection | Tested by |
|---|---|---|
| One visitor reading another's documents | A separate, randomly named collection per session | `test_vector_store.py`, and two browsers against a running app |
| Malicious or broken PDF | Size, type, page, text and passage limits. Parsing in a separate process with a time limit (and CPU and memory limits on Linux), without API keys in its environment | `test_pdf_reader.py`, `test_pipeline.py` |
| Instructions hidden in a PDF | Document text is marked as untrusted, can't close its section of the prompt, and can't imitate our citation numbers | `test_generation.py` |
| Hidden instructions leaking data through the answer | Images and links in model output are switched off; HTML is never rendered | `test_display.py`, `test_app.py` |
| Invented sources | Every citation number is checked against the passages that were provided. Sources are drawn from stored data, never from model text | `test_generation.py` |
| Keys exposed | Used only on the server, kept out of `repr`, logs and messages. `.env` and `secrets.toml` are ignored by Git | `test_providers.py` |
| One visitor using up the quota | Hourly limits on questions and recordings, and a document limit, per session | `test_app.py`, `test_limits.py` |
| Hostile file names | Path parts and unusual characters removed; shown as plain text | `test_uploads.py`, `test_display.py` |

## Known risks that remain

- **Prompt injection can't be fully prevented.** A PDF can still influence an answer about itself. The protections limit the damage: the
  model has no tools, sees only that session's documents, and its output can't load anything.
- **Secrets inside documents are not detected.** A password in an uploaded PDF is sent to the providers like any other text.
- **A correct citation is not proof.** The check shows that the cited passage exists, not that it supports the sentence.
- **Session limits can be avoided** by opening a new session. The providers' own daily limits are the real ceiling, so a determined visitor
  can use up the day's free quota. Nothing is billed on the free plans.
- **No sign-in.** Anyone with the link can use a public deployment.
- **A web address in an answer** may still appear as a clickable link. Nothing loads unless it is clicked.
- Streamlit loads the page's small tab icon from Google (`fonts.gstatic.com`).

## If a key leaks

Delete it at the provider ([Groq](https://console.groq.com/keys), [Cloudflare](https://dash.cloudflare.com/profile/api-tokens)), create a new
one, update `.env` or the deployment's secrets, and restart the app. Removing a key from a file or a chat does not make it safe again.
