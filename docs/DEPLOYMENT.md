# Deployment: Streamlit Community Cloud

VoiceRAG needs a running Python server, so it can't be hosted as a static site (for example on Netlify). A portfolio hosted there can link to it.

## Before you start

1. `python scripts/check_services.py` prints `OK` for embeddings, answer and rewriting.
2. `pytest` passes.
3. If a key was ever pasted into a chat, an issue or a commit, replace it first.
4. Recommended: switch on Zero Data Retention in Groq's [Data Controls](https://console.groq.com/settings/data-controls).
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
2. Ask "What is this document about?" and open a source.
3. Ask a follow-up, then something unrelated. The second should be refused.
4. Record a question. The browser asks for the microphone, and the text appears in the chat box for editing.
5. Press **Listen**, then **Pause**, **Resume** and **Stop**.
6. Open the link in a private window. Your document must not be there.

`https://<your-app>/_stcore/health` returns `ok` while the server is running.

## Free-tier limits

| Service | Limit | What it means here |
|---|---|---|
| Groq `gpt-oss-120b` | 100 requests a day, 10 a minute, 8,000 tokens a minute | **About 100 answers a day for all visitors together**, and two or three a minute. Other models in Settings have their own limits |
| Groq `gpt-oss-20b` | The same, counted separately | One request for each follow-up question |
| Groq `whisper-large-v3-turbo` | 100 recordings a day, 25 MB each | The app allows 60 seconds each |
| Cloudflare Workers AI | 10,000 neurons a day; `bge-m3` uses 1,075 per million tokens | Roughly 9 million tokens, or several thousand pages |
| Streamlit Community Cloud | About 690 MB to 2.7 GB of memory; sleeps after 12 hours without visitors; runs in the United States | The first visitor after a quiet period has to wake the app |

Memory, measured in a Debian 11 container on 2026-12-16 with random test vectors: about 260 MB with one session holding the maximum number of passages, and about 90 MB for each further full session. Reading a large PDF briefly needs more.

At a limit, the app explains it and stays usable. None of these plans bills you for going over. Sources: [Groq limits](https://console.groq.com/docs/rate-limits),
[Cloudflare pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/), [Streamlit limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app),
read 2026-12-16. All of them can change.

## If something goes wrong

| What you see | Likely cause |
|---|---|
| "Setup isn't finished" | A secret is missing, misspelled or under a `[section]`. The message names it. Fix it and reboot the app |
| "rejected the app's API key" | The key was deleted or lacks permission. The Cloudflare token needs Workers AI **Read** and **Edit** |
| "address was not found" | `CLOUDFLARE_ACCOUNT_ID` is wrong. It is the 32-character ID, not your email address or account name |
| "Today's free allowance ... is used up" | A daily limit. Choose another answer model in Settings, or wait |
| Documents disappear | The session ended: a reload, a lost connection or a restart. This is intended; upload them again |
| Anything else | **Manage app** in the lower right corner shows the logs |
