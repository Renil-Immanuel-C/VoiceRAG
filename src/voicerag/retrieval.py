"""Question -> ranked, source-tagged passages.

- Specific questions use semantic and keyword search together. A passage is used only if one of them gives
  real evidence for it, so an unrelated question still returns nothing.
- Questions about the document as a whole ("What is this about?") resemble no single passage, so similarity
  can't answer them. A short document is read completely. A long one gets an overview: the opening, the ending,
  any summary-like section, and samples in between.
- A named part ("the section about repairs") is found by searching for its subject, then read as a whole.
Which of these a request needs is decided in understanding.py.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, replace

from voicerag.embeddings import Embedder
from voicerag.vector_store import Hit, VectorStore

logger = logging.getLogger(__name__)

POOL = 20  # candidates taken from each search before they are combined
RRF_K = 60  # standard constant for reciprocal rank fusion
KEYWORD_COVERAGE = 0.6  # share of the question's (rarity-weighted) terms a passage needs to count as evidence
DUPLICATE_OVERLAP = 0.8  # passages sharing this share of words are treated as the same content
OVERVIEW_PASSAGES = 12  # about 2,500 tokens; documents no longer than this are read completely
SECTION_MARGIN = 0.05  # neighbouring pages whose best passage is this close to the best one belong to the same part
TITLE_PAGE_CHARS = 300  # shorter passages at the start or end are title pages and back covers

STOPWORDS = frozenset(
    """a an the and or but if of in on at to for from by with without as is are was were be been being am do does did
    can could should would will may might must have has had i me my you your we us our it its this that these those they
    them their he she his her there here what which who whom whose when where why how not no yes so than then too very
    just about into over under between up down out off again also any all each some such only own same other more most
    please tell show give get let make say says said mean means one two""".split()
)
# Words that ask for the whole document, words for a document, words that ask to go through one, and filler.
_OVERVIEW_TRIGGERS = frozenset(
    """about summary summarise summarize summarised summarized summarising summarizing overview gist outline topic topics
    theme themes subject takeaway takeaways point points idea ideas purpose aim cover covers covered tldr tl dr contents
    content recap abstract""".split()
)
DOCUMENT_NOUNS = frozenset(
    """document documents doc docs pdf pdfs file files paper papers report reports book text article manual handbook guide
    upload letter letters email contract agreement invoice receipt resume cv essay thesis brochure leaflet newsletter memo
    transcript statement notes notice""".split()
)
_READING_WORDS = frozenset("read reading explain describe discuss simplify".split())
_FILLER_WORDS = DOCUMENT_NOUNS | _READING_WORDS | frozenset(
    """uploaded main key important major general overall whole entire full brief briefly short quick quickly high
    level discussed list provide write need want know understand deal talk talks talking find
    sentence sentences paragraph words simple terms introduction conclusion conclusions""".split()
)
_CONTRACTION = re.compile(r"['’](s|t|m|re|ve|ll|d)\b")
_SUMMARY_HEADING = re.compile(
    r"^\W*(\d+(\.\d+)*\.?\s+)?(abstract|(executive )?summary|introduction|overview|conclusions?|key (points|findings|messages))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    doc_name: str
    doc_id: str
    page: int
    score: float  # cosine similarity = 1 - cosine distance; higher is better (0 for passages that were not searched for)
    match: str = "semantic"  # why it was chosen: "semantic", "keyword", "section" or "overview"


def tokenize(text: str) -> list[str]:
    """Lowercase words, with a plural "s" removed so "filters" matches "filter"."""
    words = re.findall(r"[^\W_]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


_STOP_TOKENS = frozenset(tokenize(" ".join(STOPWORDS)))


def question_words(question: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", _CONTRACTION.sub("", question.lower())))


def is_overview_question(question: str, names: set[str] | frozenset[str] = frozenset()) -> bool:
    """True if the question names nothing except the document itself. `names` holds the words of its file name."""
    words = question_words(question)
    asks = words & _OVERVIEW_TRIGGERS or (words & _READING_WORDS and words & (DOCUMENT_NOUNS | names))
    return bool(asks) and not words - STOPWORDS - _OVERVIEW_TRIGGERS - _FILLER_WORDS - names


class KeywordIndex:
    """Okapi BM25 over the stored passages (k1=1.5, b=0.75)."""

    def __init__(self, hits: list[Hit], k1: float = 1.5, b: float = 0.75) -> None:
        self.hits, self.k1, self.b = hits, k1, b
        self.docs = [Counter(tokenize(h.text)) for h in hits]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.lengths) if hits else 1.0
        self.frequency = Counter(t for d in self.docs for t in d)

    def weight(self, term: str) -> float:
        """Rarity of a term (IDF). Terms found nowhere get the highest weight."""
        n, df = len(self.docs), self.frequency[term]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, question: str, k: int) -> list[tuple[Hit, float]]:
        """Best k passages as (hit, coverage), where coverage is the share of the question they contain, 0 to 1."""
        terms = [t for t in dict.fromkeys(tokenize(question)) if t not in _STOP_TOKENS]
        total = sum(self.weight(t) for t in terms)
        if not total:
            return []
        scored = []
        for hit, doc, length in zip(self.hits, self.docs, self.lengths):
            found = [t for t in terms if t in doc]
            if found:
                norm = self.k1 * (1 - self.b + self.b * length / self.average)
                bm25 = sum(self.weight(t) * doc[t] * (self.k1 + 1) / (doc[t] + norm) for t in found)
                scored.append((bm25, hit, sum(self.weight(t) for t in found) / total))
        scored.sort(key=lambda s: s[0], reverse=True)
        return [(hit, coverage) for _, hit, coverage in scored[:k]]


def _to_chunk(hit: Hit, score: float, match: str) -> RetrievedChunk:
    m = hit.metadata
    return RetrievedChunk(hit.chunk_id, hit.text, m["doc_name"], m["doc_id"], m["page"], score, match)


def _drop_duplicates(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep the first of any near-identical passages, so repeated content can't fill every place."""
    kept: list[tuple[RetrievedChunk, set[str]]] = []
    for c in chunks:
        words = set(tokenize(c.text))
        if all(len(words & other) < DUPLICATE_OVERLAP * max(1, min(len(words), len(other))) for _, other in kept):
            kept.append((c, words))
    return [c for c, _ in kept]


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 4, min_score: float = 0.0) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_score = min_score
        model = getattr(embedder, "model", "")
        if model and store.embed_model not in (model, "unspecified"):
            raise ValueError(f"The index uses '{store.embed_model}' but questions would use '{model}'")

    def _chunks(self, doc_ids: list[str] | None) -> list[Hit]:
        return [h for h in self.store.all_chunks() if not doc_ids or h.metadata["doc_id"] in doc_ids]

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Passages that support an answer, best first. An empty list means "not in the documents"."""
        if is_overview_question(question):
            return self.overview(doc_ids)
        return self.search(question, top_k, min_score, doc_ids)

    def search(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Semantic and keyword search. Only passages with real evidence are returned."""
        k = top_k or self.top_k
        threshold = self.min_score if min_score is None else min_score
        chunks = self._chunks(doc_ids)
        if not chunks:
            return []
        semantic = self.store.query(self.embedder.embed_query(question), min(len(chunks), max(POOL, k)), doc_ids)
        keyword = KeywordIndex(chunks).search(question, max(POOL, k))

        fused: Counter[str] = Counter()
        for ranking in ([h.chunk_id for h in semantic], [h.chunk_id for h, _ in keyword]):
            for rank, chunk_id in enumerate(ranking, start=1):
                fused[chunk_id] += 1 / (RRF_K + rank)

        candidates = {h.chunk_id: _to_chunk(h, 1.0 - h.distance, "semantic") for h in semantic}
        strong = {c.chunk_id for c in candidates.values() if c.score >= threshold}
        for hit, coverage in keyword:
            if coverage >= KEYWORD_COVERAGE and hit.chunk_id not in strong:
                known = candidates.get(hit.chunk_id)
                candidates[hit.chunk_id] = replace(known, match="keyword") if known else _to_chunk(hit, 0.0, "keyword")
                strong.add(hit.chunk_id)

        ranked = [candidates[i] for i, _ in fused.most_common() if i in strong]
        found = _drop_duplicates(ranked)[:k]
        logger.info("Retrieved %d passages (%d candidates, threshold %.2f)", len(found), len(fused), threshold)
        return found

    def is_short(self, doc_ids: list[str] | None = None) -> bool:
        """True if the documents are short enough for the model to read every passage."""
        return 0 < len(self._chunks(doc_ids)) <= OVERVIEW_PASSAGES

    def overview(self, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """Passages that represent each document as a whole, in reading order."""
        documents = _by_document(self._chunks(doc_ids))
        picked: dict[str, list[RetrievedChunk]] = {}
        places, waiting = max(OVERVIEW_PASSAGES, 2 * len(documents)), len(documents)
        for doc_id, hits in sorted(documents.items(), key=lambda d: len(d[1])):  # short ones leave room for long ones
            share = places // waiting
            chosen = range(len(hits)) if len(hits) <= share else _representative(hits, share)
            picked[doc_id] = _drop_duplicates([_to_chunk(hits[i], 0.0, "overview") for i in chosen])
            places, waiting = places - len(chosen), waiting - 1
        found = [c for doc_id in documents for c in picked[doc_id]]
        logger.info("Overview: %d passages", len(found))
        return found

    def edges(self, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """The opening and ending of each document, where authors, dates and signatures are."""
        found = []
        for hits in _by_document(self._chunks(doc_ids)).values():
            chosen = hits if len(hits) <= 4 else [*hits[:3], hits[-1]]
            found += [_to_chunk(h, 0.0, "overview") for h in chosen]
        return found[:OVERVIEW_PASSAGES]

    def pages(self, numbers: tuple[int, ...], doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """Everything on these pages; -1 is the last page that has text."""
        found = []
        for hits in _by_document(self._chunks(doc_ids)).values():
            wanted = {hits[-1].metadata["page"] if n == -1 else n for n in numbers}
            found += [_to_chunk(h, 0.0, "section") for h in hits if h.metadata["page"] in wanted]
        return found[:OVERVIEW_PASSAGES]

    def section(self, topic: str, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """The part of a document that deals with `topic`, in reading order.

        The topic has to pass the same evidence check as any question. The page with the best passage is then read
        completely, together with the pages next to it that match about as well.
        """
        found = self.search(topic, top_k=POOL, doc_ids=doc_ids)
        if not found:
            return []
        anchor = max(found, key=lambda c: c.score)
        best: dict[int, float] = {}
        for c in found:
            if c.doc_id == anchor.doc_id:
                best[c.page] = max(best.get(c.page, 0.0), c.score)
        pages = {anchor.page}
        for step in (1, -1):
            page = anchor.page + step
            while best.get(page, 0.0) >= max(self.min_score, anchor.score - SECTION_MARGIN):
                pages.add(page)
                page += step
        known = {c.chunk_id: c for c in found}
        part = [
            known.get(h.chunk_id) or _to_chunk(h, 0.0, "section")
            for h in self._chunks([anchor.doc_id]) if h.metadata["page"] in pages
        ]
        nearest = sorted(part, key=lambda c: abs(c.page - anchor.page))[:OVERVIEW_PASSAGES]
        return _drop_duplicates([c for c in part if c in nearest])


def _by_document(chunks: list[Hit]) -> dict[str, list[Hit]]:
    documents: dict[str, list[Hit]] = {}
    for h in chunks:
        documents.setdefault(h.metadata["doc_id"], []).append(h)
    return documents


def _representative(hits: list[Hit], share: int) -> list[int]:
    """Positions of `share` passages that stand for a longer document."""
    full = [i for i, h in enumerate(hits) if len(h.text) >= TITLE_PAGE_CHARS]
    headed = [i for i, h in enumerate(hits) if _SUMMARY_HEADING.match(h.text)]
    ending = full[-1] if full else len(hits) - 1
    chosen = set(list(dict.fromkeys([0, ending, *full[:2], *headed[: max(1, share // 3)]]))[:share])
    while len(chosen) < share:  # the remaining places go to the middle of the widest gaps
        ordered = [*sorted(chosen), len(hits)]  # counts whatever follows the ending as a gap too
        start, end = max(zip(ordered, ordered[1:]), key=lambda gap: gap[1] - gap[0])
        chosen.add((start + end) // 2)
    return sorted(chosen)
