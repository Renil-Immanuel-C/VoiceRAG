# Deployment: Streamlit Community Cloud

VoiceRAG needs a running Python server, so it can't be hosted as a static site (for example on Netlify). A portfolio hosted there can link to it.

## Before you start

1. `python scripts/check_services.py` prints `OK` for embeddings, answer and rewriting.
2. `pytest` passes.
3. If a key was ever pasted into a chat, an issue or a commit, replace it first.
4. Recommended: switch on Zero Data Retention in Groq's [Data Controls](https://console.groq.com/settings/data-controls). **Status: not verified.** It is a setting in the Groq console that this project's tests and tooling cannot read, so nobody has confirmed it is on. Check it yourself and do not describe the app as zero-retention until you have.
5. Commit and push to GitHub. Check that neither `.env` nor `.streamlit/secrets.toml` is in the commit.

## Steps

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns the repository, and click **Create app**.
2. Choose the repository, the branch (`main`) and the main file `app.py`. Pick a subdomain if you like.
3. Open **Advanced settings**. Select **Python 3.11**, the version this project is tested with (the default is 3.12).
4. Paste this into **Secrets**, with your own values. Keep the lines at the top level, because only those become environment variables:

   ```toml
   GROQ_API_KEY = "..."
   CLOUDFLARE_ACCOUNT_ID = "..."
   CLOUDFLARE_API_TOKEN = "..."
   ```
5. Click **Deploy**. `requirements.txt` is installed automatically. `.streamlit/config.toml` is picked up from the repository root.

An app deployed from a public repository is public by default. Change that under **App settings > Sharing**; the free plan allows one private app.

## Check the live app

1. Upload a small PDF. The card should say **Ready**.
2. Press **Summarise my document**, then open a source.
3. Ask a follow-up, then something unrelated. The second should be refused.
4. Record a question. The browser asks for the microphone, and the text appears in the chat box for editing.
5. Press **Listen**, then **Pause**, **Resume** and **Stop**. Choose another voice under **Voice** and press **Preview**.
6. Press **New chat**. The first chat's document must not be listed there.
7. Open the link in a private window. Your document must not be there.
8. Open **Privacy & data** and **About VoiceRAG** from the sidebar and come back: the chat is still there. The link to the portfolio opens in a new tab.
9. Switch to **PureVoice**, allow the microphone, press **Start** and ask a question. It should be answered aloud, then listen again. **Stop** ends it. On a phone, check this on the real device: the project's tests used a simulated microphone in Chrome.

**Messages in the browser console that are not the app's.** On Streamlit Community Cloud, a signed-out visitor's console shows three failed requests (404) from the platform's own page around the app: a Heap script (`sdk.us.heap-api.com/js/heap-.js`) and two calls to `/api/v2/user/details`. None comes from VoiceRAG's files, and nothing in the app needs fixing for them. The same page also makes analytics requests of its own, described in [`SECURITY.md`](SECURITY.md).

`https://<your-app>/_stcore/health` returns `ok` while the server is running.

## Free-tier limits

| Service | Limit | What it means here |
|---|---|---|
| Groq `gpt-oss-120b` | 100 requests a day, 10 a minute, 8,000 tokens a minute | **About 100 answers a day for all visitors together**, so five visitors using their full 20 questions reach it, and two or three a minute. Other models in Settings have their own limits |
| Groq `gpt-oss-20b` | The same, counted separately | One request for each follow-up or unclear question. If it runs out, these are searched as they were typed |
| Groq `whisper-large-v3-turbo` | 100 recordings a day, 25 MB each | The app allows 60 seconds each |
| Cloudflare Workers AI | 10,000 neurons a day; `bge-m3` uses 1,075 per million tokens | Roughly 9 million tokens, or several thousand pages |
| Streamlit Community Cloud | About 690 MB to 2.7 GB of memory; sleeps after 12 hours without visitors; runs in the United States | The first visitor after a quiet period has to wake the app |

Memory, measured in a Debian 11 container on 2026-12-16 with random test vectors: about 260 MB with one session holding the maximum number of passages, and about 90 MB for each further full session. Reading a large PDF briefly needs more.

VoiceRAG's own limit, `VOICERAG_LLM_REQUESTS_PER_DAY` (300 by default), counts every request to the AI provider by all visitors together and stops before the provider would. It is in memory: a reboot starts it again, and two instances would each count separately. Set it below the provider's limits for the models you use.

When a shared limit is reached, visitors only read that the service isn't available right now. The log says which quota ran out. None of these plans bills you for going over. Sources: [Groq limits](https://console.groq.com/docs/rate-limits),
[Cloudflare pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/), [Streamlit limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app),
read 2026-12-16. All of them can change.

## Demo and production

What is acceptable for a **portfolio demo** (a public link that shows the project, with its limits stated):

- Free plans, no sign-in, no database. Documents and chats exist only while a session is open.
- In-memory limits: the app-wide daily limit starts again when the app restarts or sleeps, and each server instance counts separately.
- A per-visitor allowance kept by the browser, which clearing site data resets.
- PureVoice that is turn-based, ends a turn after about a second of silence, and is stopped with a button.
- Tested in Chrome and Edge on Windows only.
- A visitor warning not to upload confidential documents.

What would be needed before treating it as a **production service**. None of this is built, and none of it is promised:

| Gap | What would close it |
|---|---|
| Usage limits are in memory, per instance, and easy for a determined visitor to reset | Sign-in, plus a shared store for counts (a database or cache). That is new infrastructure |
| Free quotas are shared by every visitor and can run out | A paid plan with its own budget and alerts. The app would then need its own spending controls |
| No guarantee about provider data handling | Written agreements or zero-retention settings that are checked, not assumed |
| Voice cannot be interrupted by speaking, and silence detection is simple | A real-time voice service, which is paid, or much more careful audio work |
| Browsers and devices tested: Chrome and Edge on Windows | Testing on Safari, Firefox, Android and iPhone |
| Styling depends partly on Streamlit's internal element identifiers | A check after every Streamlit upgrade, or a different front end |
| The host may collect its own usage data, and `gatherUsageStats = false` does not switch off every request it makes (see [`SECURITY.md`](SECURITY.md)) | Accepting the platform's terms and saying so, or running elsewhere and inspecting the requests that run makes |
| No monitoring beyond logs | Error and uptime monitoring that does not collect user content |

**Before any public link:** replace the Groq key and the Cloudflare token (both were pasted into a chat during development), check Zero Data Retention in Groq, check the live app on a real phone, and read the **Check the live app** list above.

## If something goes wrong

| What you see | Likely cause |
|---|---|
| "Setup isn't finished" | The message names the variables the app could not find. If it names all three, none reached the app: the secrets were not saved, sit under a `[section]`, or are spelled differently. Fix them under **Settings > Secrets**, then reboot the app |
| "rejected the app's API key" | The key was deleted or lacks permission. The Cloudflare token needs Workers AI **Read** and **Edit** |
| "address was not found" | `CLOUDFLARE_ACCOUNT_ID` is wrong. It is the 32-character ID, not your email address or account name |
| "isn't available right now. It should be back within a day" | A provider's daily quota is used up; the log names it. Choose another answer model in Settings, or wait |
| "No questions left today" | The visitor's own allowance, set by `VOICERAG_QUESTIONS_PER_DAY` |
| "reached its usage limit for today" | The app-wide limit, `VOICERAG_LLM_REQUESTS_PER_DAY`. It resets at midnight UTC or when the app restarts |
| PureVoice says the microphone is blocked or unavailable | The browser needs microphone permission and an HTTPS address (or `localhost`) |
| "has no attribute" or old colours after an update | The server still has the previous version in memory. Choose **Reboot app** under **Manage app**, or restart it on your own computer |
| Documents disappear | The session ended: a reload, a lost connection or a restart. This is intended; upload them again |
| Anything else | **Manage app** in the lower right corner shows the logs |
