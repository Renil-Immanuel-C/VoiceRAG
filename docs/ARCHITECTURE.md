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
        RW[generation<br/>rewrite follow-up] --> RT[retrieval<br/>semantic + keyword, or overview]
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
| Text to speech | `text_to_speech.py`, `ui/speech.js` | Python prepares the text, the browser speaks |
| PDF extraction | `pdf_reader.py`, `pdf_worker.py` | The worker is a separate process |
| Cleaning and chunking | `text_cleaner.py`, `chunking.py` | A passage never crosses a page, so its page number is exact |
| Vector storage | `vector_store.py` | One randomly named collection per session |
| Retrieval | `retrieval.py` | |
| Prompt and answer | `generation.py` | Knows nothing about Groq |
| Citation checks | `citations.py` | |
| Conversation | `conversation.py` | What history is sent to the model |
| Limits | `limits.py` | Questions and recordings per hour |
| Flow | `pipeline.py` | Joins the steps for indexing and asking |

## Changing a provider

Every service is a base URL, a key and a model, and must offer the OpenAI-compatible API. For example, to use another
company's embeddings, set `VOICERAG_EMBED_BASE_URL`, `VOICERAG_EMBED_API_KEY` and `VOICERAG_EMBED_MODEL`. No code changes.

Vectors from different models can't be compared. Each index records its model, and the app refuses to mix them. The minimum
match (`VOICERAG_MIN_SCORE`) also belongs to one model: run `evaluation/run_retrieval.py` to measure it again after a change.

## How retrieval decides

1. **Whole-document question?** If the question names nothing except the document itself ("What is this about?", "Summarise the
   key points"), similarity can't help. The model gets the title page, the opening, summary-like sections and evenly spaced samples.
2. **Otherwise** semantic search and BM25 keyword search each rank the passages, and the rankings are merged (reciprocal rank fusion).
3. **Evidence check.** A passage is used only if its similarity reaches the threshold, or it contains at least 60% of the
   question's terms weighted by rarity. That lets an exact code such as "E07" through without lowering the threshold for everything else.
4. **Duplicates** are dropped, so repeated text can't fill every place.
5. **Nothing left?** The app says so without calling the language model.

## Why these choices

- **In-memory storage per session.** It is what makes a public demo private between visitors. The cost is that documents must be
  uploaded again after leaving the page.
- **ChromaDB** was kept because it worked. Session isolation uses separate collections, not filters, so a missing filter can't leak data.
- **A separate rewrite model.** Groq's daily limit is per model, so using `gpt-oss-20b` for rewriting leaves all of `gpt-oss-120b`'s requests for answers.
- **Transcripts are not sent automatically.** Speech recognition makes mistakes, and correcting one before sending saves a request.
