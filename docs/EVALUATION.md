# VoiceRAG evaluation

All numbers below were measured on this machine (Ryzen 4000, 16 GB RAM, RTX 3050 laptop GPU with 4 GB VRAM, Windows 11, Ollama 0.17.1) on 2026-10-30. Raw outputs are in `evaluation/results/`; every table can be regenerated with the commands in the last section.

## 1. Methodology

**Corpus.** Two documents indexed together (38 + 4 pages):
- `sample.pdf`: Dstl, *Machine Learning with Limited Data* (38 pages, real document).
- `manual.pdf`: a 4-page **synthetic** product manual I wrote (`evaluation/make_fixtures.py`) to test multi-document retrieval. It is not a real document.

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
- *Manual grading* (section 4): I read every answer against the source text.

**Pipeline under test:** the shipped defaults: chunk 800 chars / overlap 150, top-k 4, similarity threshold 0.58, `nomic-embed-text`, temperature 0.1.

## 2. Retrieval results

30 answerable questions, so **one question is worth about 3 percentage points**. Treat differences of one or two questions as noise.

### 2.1 Semantic search, default configuration (800/150, 96 chunks)

| hit@1 | hit@3 | hit@5 | hit@10 | recall@3 | recall@10 | MRR |
|---|---|---|---|---|---|---|
| 0.87 | 0.97 | 0.97 | 0.97 | 0.84 | 0.91 | 0.92 |

By category (hit@3): direct 0.92, paraphrase 1.00, multi-passage 1.00, multi-doc 1.00. Paraphrased questions did **not** do worse than direct ones, which is what semantic search is supposed to give. The one miss is `S11` (see 2.4).

Multi-passage questions have low *recall* (0.58 at k=3, 0.67 at k=5) because they need 3 pages and top-4 rarely supplies all of them.

### 2.2 Chunk size (semantic search)

| Chunk / overlap | Chunks | hit@1 | hit@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| 400 / 80 | 180 | 0.77 | 0.97 | 0.91 | 0.85 |
| **800 / 150** | 96 | 0.87 | 0.97 | 0.91 | **0.92** |
| 1200 / 200 | 66 | 0.80 | 0.93 | 0.94 | 0.87 |

800 had the best MRR, which supports keeping the default, but the gaps are only a few questions. Caveat: rankings are over chunks, and the number of chunks differs per setting, so the settings are not perfectly comparable.

### 2.3 Similarity threshold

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

### 2.4 Keyword search and hybrid search (experiment, not shipped)

BM25 keyword scores fused with semantic ranks by Reciprocal Rank Fusion (`evaluation/run_retrieval.py`):

| 800/150 | hit@1 | hit@3 | hit@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| semantic | 0.87 | 0.97 | 0.97 | 0.91 | 0.92 |
| BM25 | 0.73 | 0.93 | 1.00 | 0.93 | 0.84 |
| hybrid | 0.90 | 1.00 | 1.00 | 0.94 | 0.95 |

The same direction held at 400/80 (MRR 0.85 vs 0.94) and 1200/200 (hit@5 0.93 vs 1.00; MRR 0.87 vs 0.88). **Evidence is suggestive, not conclusive**: it is about one question in 30 at the default size.

There is a concrete failure behind it. `S11` ("What is the *Delta-Encoder*?") is missed by semantic search at all three chunk sizes, because a rare technical term has weak semantics, while keyword search matches it exactly. In the end-to-end run this produced a wrong refusal (section 3). Hybrid search is the most promising next improvement; it is not shipped yet because fusing scores also requires redesigning how the similarity threshold is applied.

## 3. End-to-end answer results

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

## 4. Manual review of every answer

I read all 76 answers (two models x 38) against the source text. **This grading was done by the AI assistant that wrote the system, not an independent human; please spot-check it** (`python evaluation/show_answers.py`).

Grades for the 30 answerable questions: **C** = correct and faithful, **P** = correct but incomplete, **CU** = correct core answer plus a statement the source doesn't support, **W** = wrong.

| | C | P | CU | W |
|---|---|---|---|---|
| qwen3:4b | 25 | 2 | 1 | 2 |
| qwen2.5:7b | 24 | 3 | 2 | 1 |

Observed failures, in order of importance:

1. **S11 wrong refusal (both models).** Retrieval did not surface the Delta-Encoder page, so the models correctly said they could not find it. This is a *retrieval* failure, and the model behaved faithfully given what it saw. Hybrid search is the targeted fix.
2. **M03 empty answer (qwen3:4b, 70 s).** The model spent its whole 2048-token output budget on reasoning and returned no text, yet the pipeline reported it as a grounded answer. **A bug in my pipeline, found by this evaluation and fixed afterwards** (empty output now returns an explicit message and `grounded=False`, covered by tests). I did not re-run the evaluation after the fix.
3. **Incomplete multi-passage answers.** M02 (both models) missed two of the four meta-learning types, and M04 (both) omitted the few-shot classification challenges, because pages 13/14 and 16 were not in the 4 retrieved passages. M03 (qwen2.5) listed only 2 of 5 refinement techniques. Top-4 retrieval is not enough for questions that need 3+ pages.
4. **Mixed answer and refusal (qwen2.5, M02).** It gave a partial answer and then appended "I could not find this in the uploaded documents." The system treats it as grounded since the text does not start with the refusal.
5. **Unsupported statements (qwen2.5).** P02: an extrapolation ("machine learning models can be trained to improve gradually with minimal initial data") that is not in the source. P04: attributed a claim about "symbolic models" to a page that does not say it. Citation verification could not catch either, because the cited page exists and is real. It only proves the cited passage exists, not that it supports the sentence.
6. **Mild conflation (qwen3, P01):** called simulated data "data augmentation".

The automatic citation check flagged qwen3's P04 as having no citation on a ground-truth page (it cited page 21, not pages 9/10). I read page 21 and it does support the answer, so I graded it C. This shows that page-level citation scoring has false alarms.

## 5. Other test cases from the brief

| Case | How tested | Result |
|---|---|---|
| Invalid PDF | unit tests: fake `.pdf`, truncated file, empty file, wrong extension, oversized file | All rejected with a clear error (`tests/test_pdf_reader.py`) |
| Scanned PDF (no text layer) | unit test with a PDF containing blank pages | `NoExtractableTextError`; nothing indexed (`tests/test_pipeline.py`) |
| Duplicate / renamed upload | unit tests | Detected by content hash, no re-embedding |

The scanned-PDF test uses a blank PDF as a stand-in. **No real scanned document was tested.**

## 6. Limitations of this evaluation

- Small: 38 questions, 2 documents, one of which I wrote. 30 answerable questions means a one-question change moves a metric by about 3 points.
- Ground truth and questions were written by the same author who built the system, from reading the documents; questions may be easier than real users' questions.
- Page-level labels: a retrieved chunk from a relevant page counts as a hit even if it is the wrong part of the page.
- Keyword correctness and page-level citation checks are crude. Manual grading was done by the AI, not independently.
- One run per model. LLM output varies between runs, and latency varies with system load (a Streamlit session was open during part of the run).
- Not evaluated: reranking, other models (qwen3.5:9b), other chunking strategies, real scanned PDFs, real-microphone speech, larger corpora.

## 7. Reproduce

```powershell
.\.venv\Scripts\python.exe evaluation\make_fixtures.py          # creates the synthetic manual
.\.venv\Scripts\python.exe -W ignore evaluation\run_retrieval.py   # about 2 min, no LLM calls
.\.venv\Scripts\python.exe -W ignore evaluation\run_answers.py qwen3:4b      # about 15 min
.\.venv\Scripts\python.exe -W ignore evaluation\run_answers.py qwen2.5:7b    # about 12 min
.\.venv\Scripts\python.exe evaluation\summarize_answers.py
.\.venv\Scripts\python.exe evaluation\show_answers.py            # read every answer
```
