# Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI[Streamlit page]
        MIC[Microphone]
        TTS[SpeechSynthesis<br/>ui/speech.js]
    end

    subgraph Server["App server: one in-memory workspace per session"]
        PDF[pdf_reader + pdf_worker<br/>separate process, time limit] --> CL[text_cleaner]
        CL --> CH[chunking<br/>one page per passage]
        CH --> EM[embeddings]
        EM --> VS[(vector_store<br/>ChromaDB in memory)]
        ST[speech_to_text<br/>format, length, silence checks]
        RW[understanding<br/>rules, or the small model] --> RT[retrieval<br/>search, section, page or overview]
        VS --> RT
        RT -->|no evidence| NO[Refuse without<br/>calling the model]
        RT --> GE[generation<br/>grounded prompt]
        GE --> CI[citations<br/>check against passages]
    end

    subgraph Hosted["Hosted services"]
        CF[Cloudflare Workers AI<br/>bge-m3]
        GQ[Groq<br/>gpt-oss-120b / 20b]
        WH[Groq<br/>whisper-large-v3-turbo]
    end

    UI -->|PDF| PDF
    EM <--> CF
    RT <-->|question| CF
    MIC -->|recording| ST
    ST <--> WH
    ST -->|text to edit| UI
    UI -->|question| RW
    RW <--> GQ
    GE <--> GQ
    CI -->|answer + sources| UI
    UI --> TTS
```

## Who does what

| Responsibility | Module | Notes |
|---|---|---|
| Settings | `config.py` | Environment, then `.env`, then defaults |
| Talking to hosted services | `providers.py` | One client type and one place that turns errors into readable text |
| Language model | `llm.py` | Implements the `ChatModel` protocol defined in `generation.py` |
| Embeddings | `embeddings.py` | Implements the `Embedder` protocol |
| Speech to text | `speech_to_text.py` | Checks a recording before sending it |
| Text to speech | `text_to_speech.py`, `ui/speech_engine.js`, `ui/speech.js`, `ui/speech_settings.js` | Python prepares the text, the browser speaks. One engine per page is shared by every Listen button and the voice settings |
| PDF extraction | `pdf_reader.py`, `pdf_worker.py` | The worker is a separate process |
| Cleaning and chunking | `text_cleaner.py`, `chunking.py` | A passage never crosses a page, so its page number is exact |
| Vector storage | `vector_store.py` | One randomly named collection per chat |
| What a request asks for | `understanding.py` | Rules for clear wording, and the checks on the small model's reply |
| Retrieval | `retrieval.py` | Search, sections, pages and overviews |
| Prompt and answer | `generation.py` | Knows nothing about Groq |
| Citation checks | `citations.py` | |
| Chats | `workspace.py` | Up to five per session, deleted with it |
| Conversation | `conversation.py` | What history is sent to the model |
| Limits | `limits.py`, `ui/usage.js` | Daily questions per visitor; attempts and recordings per hour; the app-wide daily request limit (`AppBudget`), shared by every session of one server |
| PureVoice | `ui/purevoice.js`, `speech_to_text.decode_turn` | The browser detects speech and silence and sends one WAV per turn; Python checks it and runs the same transcription and answer flow as typed questions |
| Pages | `app.py`, `app_pages/` | Workspace, Privacy & data and About, with `st.navigation`; the chats live in the session, so moving between pages keeps them |
| Flow | `pipeline.py` | Joins the steps for indexing and asking |
| About and credit | `about.py` | The product's facts and the portfolio link, in one place; `tests/test_about.py` checks the technology list against the code |

## Changing a provider

Every service is a base URL, a key and a model, and must offer the OpenAI-compatible API. For example, to use another
company's embeddings, set `VOICERAG_EMBED_BASE_URL`, `VOICERAG_EMBED_API_KEY` and `VOICERAG_EMBED_MODEL`. No code changes.

Vectors from different models can't be compared. Each index records its model, and the app refuses to mix them. The minimum
match (`VOICERAG_MIN_SCORE`) also belongs to one model: run `evaluation/run_retrieval.py` to measure it again after a change.

## How retrieval decides

1. **What is wanted?** (`understanding.py`) "Summarise the letter" resembles no passage in the letter, so similarity can't help with it.
   Rules recognise clear wording at no cost. The small model is asked only when a request is a follow-up, mentions a document or a part
   of one, or finds nothing. It returns a category, a rewritten question and the documents, pages or section meant. Every value is checked.

   | Category | What the answer model gets |
   |---|---|
   | Whole document | All of a short document (up to 12 passages). Otherwise the opening, the ending, summary-like sections and samples |
   | Section or page | The page that matches the subject best, with neighbouring pages that match about as well, or the pages named |
   | About the document (author, date) | The opening and the ending |
   | List of documents | Nothing: the app answers from its own records |
   | Search | The result of steps 2 to 4. If there is none and the documents are short, their full text |
   | General | The result of steps 2 to 4 only |

2. **For a search,** semantic search and BM25 keyword search each rank the passages, and the rankings are merged (reciprocal rank fusion).
3. **Evidence check.** A passage is used only if its similarity reaches the threshold, or it contains at least 60% of the
   question's terms weighted by rarity. That lets an exact code such as "E07" through without lowering the threshold for everything else.
4. **Duplicates** are dropped, so repeated text can't fill every place.
5. **Nothing left?** The app says so without calling the answer model.

The threshold is the same for every search, including the search for a section. Reading a short document in full is not a lower
threshold: the model sees all there is and must still cite it or say that the answer isn't there. If the small model is unavailable or
replies with something unusable, the app searches for the original question.

## Why these choices

- **In-memory storage per session.** It is what makes a public demo private between visitors. The cost is that documents must be
  uploaded again after leaving the page.
- **ChromaDB** was kept because it worked. Isolation between sessions and between chats uses separate collections, not filters, so a missing filter can't leak data.
- **A separate small model.** Groq's daily limit is per model, so using `gpt-oss-20b` to understand requests leaves all of `gpt-oss-120b`'s requests for answers.
- **The daily allowance is kept by the visitor's browser** as a date and a number, and the server only ever raises its own count from it.
  That survives a reload without accounts, a database, or anything that identifies the visitor. The cost is that clearing site data resets it.
- **The upload box empties itself** after indexing, so the document cards are the only list and the two can't disagree.
- **The logo shows what the app is doing.** Its states are decided in `ui/theme.css` from what is on the page: a marker while something is indexed or transcribed, another while an answer is written, the Cancel button while recording, and an attribute that `speech_engine.js` sets while an answer is read aloud. Idle is a slow loop; after an error the logo stands still in amber. With reduced motion nothing moves and only the colour changes.
- **Restart the server after changing the code.** Streamlit reads `app.py` again for every run but keeps imported modules and cached objects, such as open chats and the files in `ui/`. A new `app.py` can then meet an old `Chat` and fail with "'Chat' object has no attribute ...". Reloading modules under a running server was tried and removed: visitors share them, so a run that was under way could cache an object of the old classes, and the next visitor's `except GenerationError` no longer caught its errors.
- **Stop is a button in `st.bottom`,** shown while an answer is written and placed over the send button by `theme.css`. The chat box has a Stop of its own, but only for typed questions, and it leaves the half-written answer on the page. Pressing a button ends the run and starts the next one, which draws the chat without it. A stopped question counts towards the daily allowance, because it has usually been sent by then.
- **The loading screen covers real work.** It is sent before the slow imports and fades once the page is complete. It stays for at least 1.2 seconds so that it can be read; a click or key ends that sooner. With reduced motion there is no minimum.
- **The theme buttons press Streamlit's own, hidden menu** (`ui/top_bar.js`), because that switches without a reload, and a reload would delete the visitor's chats.
- **Titles come from the content, not a model.** `workspace.title_from()` turns `motivation_letter.pdf` into "Motivation Letter", and the first question into a short title when the file name says nothing (`scan_0012.pdf`). It costs no request. A title the visitor typed is never replaced.
- **The source panel shows stored data only.** A click on a citation badge (`ui/composer.js`) sends the answer's id and the number to Python, which opens the panel only if that answer really cites that passage. The text, page and score come from the stored passage, never from the model.
- **The app-wide limit is taken where requests are sent** (`llm.py`, `speech_to_text.py`), so every request counts, from any page or mode, and none is sent once it is used up. Failed requests count too, because the provider counts them, and the OpenAI client's own retries are inside one request and count once. Silence that is rejected before sending costs nothing. The visitor's own allowance is different: a failed question is given back.
- **PureVoice is turn-based on purpose.** Real-time voice services cost money; this uses the free transcription and the browser's own voices. The browser measures the level of the microphone signal against a moving noise floor: speech starts a turn, about a second of silence ends it, and the turn is sent as a 16 kHz WAV. While an answer is prepared or read aloud, what the microphone picks up is ignored, so the app's own voice can't be taken for a question. The microphone is released when PureVoice stops or the visitor leaves it.
- **Add existing document copies stored vectors** (`vector_store.copy_document_to`) from one chat's collection into another's. Nothing is embedded again, and the collections stay separate, so a search still sees one chat only. Copying between different embedding models is refused.
- **Dialogs need the colour scheme copied.** Streamlit sets it on its app element; dialogs are outside it. `composer.js` copies it to the page root so that `light-dark()` colours are right there too.
- **Icons are CSS masks.** `app.py` turns the Lucide files in `ui/icons/` into CSS variables, and `theme.css` draws them in place of Streamlit's own icons. They take the colour of the text around them.
- **A suggestion can come before the document.** The card opens the file dialog from the browser (`ui/composer.js`), the choice is kept in the chat, and it runs once a document is ready. The dialog belongs to an input of our own, because the click redraws the page and Streamlit replaces its own.
- **The theme depends on Streamlit's test ids** (`data-testid`), which can change between versions. The pinned version in `requirements.txt` keeps this stable. Check the page after an upgrade.
- **Pausing speech stops it and remembers the word.** Browsers disagree on what their own pause does, and this way a new voice or speed
  applies from the next word.
- **The list of voices never reaches the server**, because it can be used to recognise a device.
- **Transcripts are not sent automatically.** Speech recognition makes mistakes, and correcting one before sending saves a request.
