"""Real speech round trip: text -> TTS -> Whisper -> text, with word-level accuracy.

Usage: python scripts/voice_roundtrip.py
Uses your real Windows voice and the configured Whisper model. Note this tests
synthetic speech, not a human voice through a microphone.
"""

import re
import time

from voicerag.config import Settings
from voicerag.speech_to_text import Transcriber
from voicerag.text_to_speech import synthesize

SENTENCES = [
    "What is few-shot learning?",
    "How does transfer learning help when training data is limited?",
    "Explain data augmentation for small image datasets.",
    "What are prototypical networks and matching networks?",
]


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower().replace("-", " "))


def word_errors(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over words (substitutions + insertions + deletions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def main() -> None:
    cfg = Settings.from_env()
    stt = Transcriber(cfg.stt_model, cfg.stt_device, cfg.stt_compute_type, cfg.stt_language)
    print(f"Whisper model: {cfg.stt_model} ({cfg.stt_device}/{cfg.stt_compute_type})")
    errors = total = 0
    for s in SENTENCES:
        t = time.perf_counter()
        wav = synthesize(s, cfg.tts_rate)
        t_tts = time.perf_counter() - t
        t = time.perf_counter()
        heard = stt.transcribe(wav)
        t_stt = time.perf_counter() - t
        e = word_errors(words(s), words(heard))
        errors, total = errors + e, total + len(words(s))
        print(f"\n  said : {s}\n  heard: {heard}\n  word errors {e}/{len(words(s))}  tts {t_tts:.1f}s  stt {t_stt:.1f}s")
    print(f"\nWord error rate over {len(SENTENCES)} sentences: {errors}/{total} = {errors / total:.1%}")


if __name__ == "__main__":
    main()
