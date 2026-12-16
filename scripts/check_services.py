"""Make one small real call to each hosted service, to confirm the keys and models work.

Usage: python scripts/check_services.py [recording.wav]
Prints no keys. With a recording, its transcription is shown; otherwise speech recognition is skipped.
Uses a few of the free daily requests.
"""

import sys
import time
from pathlib import Path

from voicerag.config import Settings
from voicerag.embeddings import EmbeddingError, make_embedder
from voicerag.generation import GenerationError
from voicerag.llm import make_generator
from voicerag.retrieval import RetrievedChunk
from voicerag.speech_to_text import TranscriptionError, make_transcriber


def similarity(a: list[float], b: list[float]) -> float:
    norm = lambda v: sum(x * x for x in v) ** 0.5  # noqa: E731
    return sum(x * y for x, y in zip(a, b)) / (norm(a) * norm(b))


def embeddings(cfg: Settings) -> str:
    embedder = make_embedder(cfg)
    related, unrelated = embedder.embed_documents(["The battery charges in 3 hours.", "Cats sleep most of the day."])
    query = embedder.embed_query("How long does charging take?")
    a, b = similarity(query, related), similarity(query, unrelated)
    if a <= b:
        raise EmbeddingError(f"Unexpected result: related text scored {a:.2f}, unrelated {b:.2f}")
    return f"{cfg.embed_model}, {len(query)} dimensions, related {a:.2f} > unrelated {b:.2f}"


def answer(cfg: Settings) -> str:
    passage = RetrievedChunk("c1", "The battery charges in 3 hours.", "manual.pdf", "d1", 2, 0.9)
    result = make_generator(cfg).answer("How long does charging take?", [passage])
    if not result.grounded:
        raise GenerationError(f"The answer had no citation: {result.text}")
    return f"{cfg.llm_model}, {result.latency_s:.1f} s: {result.text}"


def rewriting(cfg: Settings) -> str:
    history = [
        {"role": "user", "content": "What is the AcmeBot X1?"},
        {"role": "assistant", "content": "A robot vacuum cleaner."},
    ]
    return f"{cfg.rewrite_model}: {make_generator(cfg).condense_question('How long does it charge?', history)}"


def speech(cfg: Settings) -> str:
    if len(sys.argv) < 2:
        return "skipped (no recording given)"
    return f"{cfg.stt_model}: {make_transcriber(cfg).transcribe(Path(sys.argv[1]).read_bytes())!r}"


def main() -> int:
    cfg = Settings.from_env()
    if cfg.missing_keys():
        print("Missing:", ", ".join(cfg.missing_keys()))
    failures = 0
    for check in (embeddings, answer, rewriting, speech):
        started = time.perf_counter()
        try:
            print(f"OK    {check.__name__:11s} {check(cfg)}  [{time.perf_counter() - started:.1f} s]")
        except (EmbeddingError, GenerationError, TranscriptionError) as exc:
            failures += 1
            print(f"FAIL  {check.__name__:11s} {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
