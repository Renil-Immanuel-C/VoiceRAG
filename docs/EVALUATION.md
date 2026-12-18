# VoiceRAG evaluation

Part 1 covers the current version, which uses hosted models (measured 2026-12-16). Part 2 is the earlier local version (2026-10-30), kept as a record.

# Part 1: current version

## 1. What was measured, and what was not

| Part | Used in the evaluation |
|---|---|
| Embeddings for section 2 (retrieval) | `@cf/baai/bge-m3` on Cloudflare, live |
| Answers | `openai/gpt-oss-120b` on Groq, live |
| Follow-up rewriting | `openai/gpt-oss-20b` on Groq, live |
| Settings | The app's defaults: 800/150 passages, top 4, threshold 0.50 |

**One difference in section 3:** the answers were generated before the Cloudflare account existed, with embeddings from a local copy of the same `bge-m3` model. When retrieval was measured again on Cloudflare, it returned the same pages for all 66 questions (in a different order for two), and scores differed by at most 0.002. The answers were therefore not generated again.

**Documents:** the same two as in Part 2: a real 38-page report and a synthetic 4-page manual.

**Questions:** 66, of which 44 can be answered from the documents and 22 can't. The original 38 questions were kept. 28 were added: broad questions ("What is this document about?"), follow-ups, exact terms, and more unanswerable and unrelated ones.

## 2. Retrieval

44 answerable questions, so one question is about 2 percentage points.

| | Found a right page | Right page first | Recall | MRR |
|---|---|---|---|---|
| Semantic search only | 0.82 | 0.82 | 0.74 | 0.82 |
| The app (semantic + keyword, overview for broad questions) | **0.98** | 0.89 | 0.87 | 0.93 |

- All 7 broad questions found relevant pages.
- All 14 unrelated questions were rejected without calling the language model.
- **The margin is narrow.** The highest score of an unrelated question was 0.496 and the threshold is 0.50. Two answerable questions scored below the threshold (0.419 and 0.435), so similarity alone can't separate the two groups. That is why an exact keyword match also counts as evidence.
- The only miss was K03 ("Which approach is linked to Challenger 2?"). It was left as it is: tuning for one question would fit the test, not the app.

## 3. Answers

| | Result |
|---|---|
| Answerable questions answered, with at least one citation | 42 of 44 |
| Unanswerable questions refused | 22 of 22 |
| Cited a page marked as relevant | 42 of 42 answers |
| Invented citation numbers | 0 |
| Automatic keyword check | 36 of 44 (82%) |
| Time per question, median / 95th percentile | 0.8 s / 1.4 s |

Each of the 42 answers was then read against the source pages:

| Grade | Count | Questions |
|---|---|---|
| Correct and supported | 39 | |
| Correct but incomplete | 2 | M02 gave two of the four types of meta-learning. M04 left out the challenges of few-shot classification |
| Small unsupported statement | 1 | P02 attributed to infants some abilities that the report describes for people in general |
| Not found | 2 | K02, K03 |

K02 ("What is Big Transfer (BiT)?") is debatable: the passage found only lists the paper's title, so refusing was reasonable. The grading was done by an AI model during development, so this is **not an independent review**. Please check some answers yourself with `python evaluation/show_answers.py`.

**The keyword check was changed after the run.** It first gave 61%, because the model writes special hyphens and narrow spaces ("proof‑of‑concept", "80 %") that did not match the expected text. The check now treats them as ordinary characters, which gives 82%. The scores of the older models did not change.

## 4. Compared with the earlier version

On questions both versions were given, the main improvement is S11 ("What is the Delta-Encoder?"). The earlier version wrongly refused it; keyword search now finds it. The totals in Parts 1 and 2 can't be compared directly, because the question sets differ.

## 5. Limits of this evaluation

- Two documents, one of them synthetic, and one run.
- The questions were written by people and tools that worked on the app, not by independent users.
- The threshold was chosen using these same questions, so results on other documents may be worse.
- Speech was tested with one synthetic recording. Real voices, accents and background noise were not.
- No real scanned PDF was tested, only pages without text.

## 6. Reproduce

```powershell
pip install -r requirements-dev.txt
python evaluation/sample_report.py      # downloads and verifies the public report
python evaluation/make_fixtures.py      # creates the synthetic manual
python evaluation/run_retrieval.py      # embeddings only
python evaluation/run_answers.py        # one Groq request per question, plus rewrites: about half a day's free quota
python evaluation/summarize_answers.py
python evaluation/show_answers.py       # read every answer
```

`run_answers.py` can be interrupted: it continues where it stopped.

## 7. Understanding requests

Added on 2026-12-17, after real use showed that "Summarise the letter" and "Can you read the document?" found nothing, although a letter
had been uploaded. The 66 questions above contain no such wording, so they had not shown the problem.

**Causes**

1. Whole-document questions were recognised by a word list without "letter", "read" or "explain".
2. Follow-ups were rewritten before that check, which could change the request. "Summarise the document" became "Summarise the conversation".
3. Overviews of documents with 5 or more passages left out the ending.
4. Sections, page numbers, documents named in the question and "which documents do you have?" had no handling.

**Test:** [`requests.json`](../evaluation/requests.json), run through the app's own request handling with live services. It checks which
passages reach the answer model, not the answer. The 49 requests were written and measured on the old code before the fix. 9 were added later
from a first run with fresh wording.

| Request | Before (49) | After (the same 49) | After (all 58) |
|---|---|---|---|
| Whole document | 4 of 22 | 22 | 28 of 28 |
| Section or page | 0 of 6 | 6 | 6 of 7 |
| List of documents | 0 of 3 | 3 | 3 of 3 |
| Specific fact | 9 of 11 | 11 | 12 of 12 |
| Unrelated, nothing may be found | 7 of 7 | 7 | 8 of 8 |
| **Total** | **20** | **49** | **57** |

- The threshold stayed at 0.50. The results in section 2 are unchanged, including all 14 unrelated questions rejected.
- The miss is X06 ("What does the part on semi-supervised learning say?"). It was treated as a search, which found the right page and one more.
- 33 of the 58 requests needed the small model.
- When the small model's daily limit had run out, a run got 34 of 58. The fallback was improved afterwards; that improvement is covered by unit tests only.

**Answers:** 26 requests were also answered by `gpt-oss-120b` and read against the documents. 14 were answered from the right passages,
with citations, and one correctly said that the page asked for doesn't exist. All 8 questions that the documents don't answer were refused. Three went wrong: "List every date mentioned" listed the documents,
"Who wrote this report?" was refused although the report names its organisation, and "Is this good news or bad news?" was refused although the
whole letter had been read. The first two were changed afterwards. The third was left: a question that asks for a judgement may be refused, because the model is told to state only what the text says.

**Limits:** the requests were written by the same people and tools that made the fix, one of the two groups of wording was known while making it, and two of the three
documents are synthetic. The answers in section 3 were not generated again.

Run it with `python evaluation/run_requests.py`.

# Part 2: earlier local version (historical)

> This part describes a version that ran language, embedding and speech models locally through Ollama. The app no longer works that way. The commands at the end need the code from commit `7a82f6a` or earlier.

All numbers below were measured on this machine (Ryzen 4000, 16 GB RAM, RTX 3050 laptop GPU with 4 GB VRAM, Windows 11, Ollama 0.17.1) on 2026-10-30. Raw outputs are in `evaluation/results/`; every table can be regenerated with the commands in the last section.

### 1. Methodology

**Corpus.** Two documents indexed together (38 + 4 pages):
- `sample.pdf`: Dstl, *Machine Learning with Limited Data*, original version (38 pages, real document). It is **not stored in this repository**: `python evaluation/sample_report.py` downloads it from GOV.UK and verifies its SHA-256, because the dataset's page numbers refer to this exact file. Crown copyright 2020, Dstl; Open Government Licence v3.0 except where otherwise stated in the document.
- `manual.pdf`: a 4-page **synthetic** product manual generated by `evaluation/make_fixtures.py` to test multi-document retrieval. It is not a real document.

**Question set** (`evaluation/dataset.json`, 38 questions, written by hand after reading the full PDF text):

| Category | n | Purpose |
|---|---|---|
| direct | 13 | Answer stated in one place, wording close to the source |
| paraphrase | 7 | Different words from the source |
| multi_passage | 4 | Needs several pages |
| insufficient | 4 | On-topic but not answered by the document |
| unrelated | 3 | Nothing to do with the document |
| multi_doc | 7 | Questions about the second document (6 answerable, 1 not) |

30 questions are answerable, 8 are not. (D01–D06 are answerable manual questions; D07 is not. The 4 "insufficient" questions plus D07 make 5 on-topic-but-unanswerable questions.)

**Ground truth** is the set of PDF pages that contain the answer (page level, not chunk level, so the same labels remain valid when chunking changes).

**Metrics.**
- *Hit@k*: any of the top-k retrieved chunks is from a relevant page. *Recall@k*: fraction of the relevant pages found in the top-k chunks. *MRR*: mean of 1/rank of the first relevant chunk. All computed in `src/voicerag/metrics.py` (unit-tested).
- *Keyword-correct*: automatic check that required terms appear in the answer. Crude: can miss correct paraphrases and accept answers that merely mention the words.
- *Citation on relevant page*: at least one cited passage comes from a ground-truth page.
- *Refusal accuracy*: for unanswerable questions, the system declined to answer.
- *Manual grading* (section 4): every answer was read against the source text.

**Pipeline under test:** the shipped defaults: chunk 800 chars / overlap 150, top-k 4, similarity threshold 0.58, `nomic-embed-text`, temperature 0.1.

### 2. Retrieval results

30 answerable questions, so **one question is worth about 3 percentage points**. Treat differences of one or two questions as noise.

#### 2.1 Semantic search, default configuration (800/150, 96 chunks)

| hit@1 | hit@3 | hit@5 | hit@10 | recall@3 | recall@10 | MRR |
|---|---|---|---|---|---|---|
| 0.87 | 0.97 | 0.97 | 0.97 | 0.84 | 0.91 | 0.92 |

By category (hit@3): direct 0.92, paraphrase 1.00, multi-passage 1.00, multi-doc 1.00. Paraphrased questions did **not** do worse than direct ones, which is what semantic search is supposed to give. The one miss is `S11` (see 2.4).

Multi-passage questions have low *recall* (0.58 at k=3, 0.67 at k=5) because they need 3 pages and top-4 rarely supplies all of them.

#### 2.2 Chunk size (semantic search)

| Chunk / overlap | Chunks | hit@1 | hit@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| 400 / 80 | 180 | 0.77 | 0.97 | 0.91 | 0.85 |
| **800 / 150** | 96 | 0.87 | 0.97 | 0.91 | **0.92** |
| 1200 / 200 | 66 | 0.80 | 0.93 | 0.94 | 0.87 |

800 had the best MRR, which supports keeping the default, but the gaps are only a few questions. Caveat: rankings are over chunks, and the number of chunks differs per setting, so the settings are not perfectly comparable.

#### 2.3 Similarity threshold

Top-1 cosine similarity per question type (800/150):

| Question type | n | min | median | max |
|---|---|---|---|---|
| answerable | 30 | 0.619 | 0.767 | 0.867 |
| insufficient (on-topic, not answered) | 5 | 0.654 | 0.752 | 0.832 |
| unrelated | 3 | 0.512 | 0.528 | 0.566 |

Gating on the top-1 score:

| threshold | answerable kept | insufficient rejected | unrelated rejected |
|---|---|---|---|
| 0.55 | 100% | 0% | 67% |
| 0.60 | 100% | 0% | 100% |
| 0.64 | 93% | 0% | 100% |
| 0.70 | 77% | 40% | 100% |

**Conclusions.**
1. Off-topic questions are separable: all three scored below every answerable question. The default `min_score = 0.58` sits in the gap (0.566 to 0.619). This rejects them in about 0.05 s with no LLM call.
2. **A threshold cannot catch "insufficient" questions.** They score like real ones (up to 0.83), because they are about the same topic. Raising the threshold to catch them (0.70) throws away 23% of answerable questions. Those must be handled by the LLM's refusal behaviour (section 3).
3. **Limits of this calibration:** only 3 unrelated questions and one document pair. The gap between 0.566 and 0.619 is narrow. On other documents the threshold may reject valid questions, which is why it is configurable (`VOICERAG_MIN_SCORE`, and a UI slider).

#### 2.4 Keyword search and hybrid search (experiment, not shipped)

BM25 keyword scores fused with semantic ranks by Reciprocal Rank Fusion (`evaluation/run_retrieval.py`):

| 800/150 | hit@1 | hit@3 | hit@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| semantic | 0.87 | 0.97 | 0.97 | 0.91 | 0.92 |
| BM25 | 0.73 | 0.93 | 1.00 | 0.93 | 0.84 |
| hybrid | 0.90 | 1.00 | 1.00 | 0.94 | 0.95 |

The same direction held at 400/80 (MRR 0.85 vs 0.94) and 1200/200 (hit@5 0.93 vs 1.00; MRR 0.87 vs 0.88). **Evidence is suggestive, not conclusive**: it is about one question in 30 at the default size.

There is a concrete failure behind it. `S11` ("What is the *Delta-Encoder*?") is missed by semantic search at all three chunk sizes, because a rare technical term has weak semantics, while keyword search matches it exactly. In the end-to-end run this produced a wrong refusal (section 3). Hybrid search is the most promising next improvement; it is not shipped yet because fusing scores also requires redesigning how the similarity threshold is applied.

### 3. End-to-end answer results

Full pipeline, real LLMs, all 38 questions, same retrieval settings for both models.

| | qwen3:4b | qwen2.5:7b |
|---|---|---|
| Answered (answerable, n=30) | 97% (29) | 97% (29) |
| Keyword-correct (automatic) | 93% (28) | 93% (28) |
| Citation on a relevant page | 90% | 97% |
| Invalid citations removed | 0 | 0 |
| Unanswerable correctly refused (n=8) | 100% | 100% |
| Latency, all 38: p50 / p95 | 20.4 s / 67.5 s | 15.9 s / 28.9 s |
| Latency, LLM calls only (n=35): p50 / p95 | 21.7 s / 67.5 s | 16.3 s / 28.9 s |

- The 8 unanswerable questions: 3 unrelated ones were stopped by the threshold gate without calling the LLM; the other 5 (4 insufficient + 1 manual question about Alexa) reached the model and **both models refused all 5**. No fabricated answer to any unanswerable question.
- Multi-document: all 6 answerable manual questions retrieved the right page and both models answered correctly (D01–D06). Cross-document leakage into the displayed sources was small: among the 30 `sample.pdf` questions only S11 (the retrieval failure) showed a manual page (manual p.4), and 3 manual questions (D02, D06, D07) showed 1 to 3 `sample.pdf` pages as lower-ranked filler. There were **zero cross-document citations** from either model.
- Latency: the first query of a run includes loading the embedding model (about 4 s). qwen3:4b's slow tail (44 to 70 s on four questions) is its thinking phase. qwen2.5:7b has no thinking phase and was faster despite being the larger model. Both run partly on CPU with 4 GB VRAM. One run per model, no repetition, so these are indicative only.

### 4. Manual review of every answer

All 76 answers (two models x 38) were read against the source text. **This grading was done by a single reviewer who also built the system, not by an independent party; please spot-check it** (`python evaluation/show_answers.py`).

Grades for the 30 answerable questions: **C** = correct and faithful, **P** = correct but incomplete, **CU** = correct core answer plus a statement the source doesn't support, **W** = wrong.

| | C | P | CU | W |
|---|---|---|---|---|
| qwen3:4b | 25 | 2 | 1 | 2 |
| qwen2.5:7b | 24 | 3 | 2 | 1 |

Observed failures, in order of importance:

1. **S11 wrong refusal (both models).** Retrieval did not surface the Delta-Encoder page, so the models correctly said they could not find it. This is a *retrieval* failure, and the model behaved faithfully given what it saw. Hybrid search is the targeted fix.
2. **M03 empty answer (qwen3:4b, 70 s).** The model spent its whole 2048-token output budget on reasoning and returned no text, yet the pipeline reported it as a grounded answer. **A bug in the pipeline, found by this evaluation and fixed afterwards** (empty output now returns an explicit message and `grounded=False`, covered by tests). I did not re-run the evaluation after the fix.
3. **Incomplete multi-passage answers.** M02 (both models) missed two of the four meta-learning types, and M04 (both) omitted the few-shot classification challenges, because pages 13/14 and 16 were not in the 4 retrieved passages. M03 (qwen2.5) listed only 2 of 5 refinement techniques. Top-4 retrieval is not enough for questions that need 3+ pages.
4. **Mixed answer and refusal (qwen2.5, M02).** It gave a partial answer and then appended "I could not find this in the uploaded documents." The system treats it as grounded since the text does not start with the refusal.
5. **Unsupported statements (qwen2.5).** P02: an extrapolation ("machine learning models can be trained to improve gradually with minimal initial data") that is not in the source. P04: attributed a claim about "symbolic models" to a page that does not say it. Citation verification could not catch either, because the cited page exists and is real. It only proves the cited passage exists, not that it supports the sentence.
6. **Mild conflation (qwen3, P01):** called simulated data "data augmentation".

The automatic citation check flagged qwen3's P04 as having no citation on a ground-truth page (it cited page 21, not pages 9/10). Page 21 was read and it does support the answer, so it was graded C. This shows that page-level citation scoring has false alarms.

### 5. Other test cases from the brief

| Case | How tested | Result |
|---|---|---|
| Invalid PDF | unit tests: fake `.pdf`, truncated file, empty file, wrong extension, oversized file | All rejected with a clear error (`tests/test_pdf_reader.py`) |
| Scanned PDF (no text layer) | unit test with a PDF containing blank pages | `NoExtractableTextError`; nothing indexed (`tests/test_pipeline.py`) |
| Duplicate / renamed upload | unit tests | Detected by content hash, no re-embedding |

The scanned-PDF test uses a blank PDF as a stand-in. **No real scanned document was tested.**

### 6. Limitations of this evaluation

- Small: 38 questions, 2 documents, one of which is synthetic. 30 answerable questions means a one-question change moves a metric by about 3 points.
- Ground truth and questions were written by the same person who built the system, from reading the documents; questions may be easier than real users' questions.
- Page-level labels: a retrieved chunk from a relevant page counts as a hit even if it is the wrong part of the page.
- Keyword correctness and page-level citation checks are crude. Manual grading was done by a single, non-independent reviewer.
- One run per model. LLM output varies between runs, and latency varies with system load (a Streamlit session was open during part of the run).
- Not evaluated: reranking, other models (qwen3.5:9b), other chunking strategies, real scanned PDFs, real-microphone speech, larger corpora.

### 7. Reproduce

```powershell
.\.venv\Scripts\python.exe evaluation\make_fixtures.py          # creates the synthetic manual
.\.venv\Scripts\python.exe -W ignore evaluation\run_retrieval.py   # about 2 min, no LLM calls
.\.venv\Scripts\python.exe -W ignore evaluation\run_answers.py qwen3:4b      # about 15 min
.\.venv\Scripts\python.exe -W ignore evaluation\run_answers.py qwen2.5:7b    # about 12 min
.\.venv\Scripts\python.exe evaluation\summarize_answers.py
.\.venv\Scripts\python.exe evaluation\show_answers.py            # read every answer
```
