"""All settings, from the environment or `.env`. Every limit of the service is one line here."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL = "grounded-occ"  # made from ./Modelfile


def env(name: str, default):
    """A setting that is read when the settings are made; the default gives the type."""
    return field(default_factory=lambda: type(default)(os.getenv(name) or default))


@dataclass(frozen=True)
class Settings:
    corpus: Path = env("CORPUS_DIR", ROOT / "data" / "corpus")
    cache_dir: Path = env("CACHE_DIR", ROOT / ".cache")  # search models and piece vectors
    database: Path = env("DATABASE", ROOT / "var" / "service.db")  # answers and traces
    piece_words: int = env("PIECE_WORDS", 220)
    embed_threads: int = env("EMBED_THREADS", 0)  # 0: all cores

    provider: str = env("LLM_PROVIDER", "ollama")  # ollama | openai (and everything compatible) | anthropic
    model: str = env("LLM_MODEL", "")
    base_url: str = env("OPENAI_BASE_URL", "")
    price_in: float = env("PRICE_IN", 0.0)  # USD per million tokens, for the cost in traces and dashboard
    price_out: float = env("PRICE_OUT", 0.0)

    model_seconds: float = env("MODEL_SECONDS", 60.0)  # for writing one answer
    model_slots: int = env("MODEL_SLOTS", 1)  # answers written at the same time
    model_queue: int = env("MODEL_QUEUE", 8)  # questions that may wait for a slot ...
    queue_seconds: float = env("QUEUE_SECONDS", 30.0)  # ... for this long
    failures_to_pause: int = env("FAILURES_TO_PAUSE", 3)  # in a row; then the model is left alone ...
    pause_seconds: float = env("PAUSE_SECONDS", 30.0)  # ... for this long

    rate_per_minute: float = env("RATE_PER_MINUTE", 30.0)  # per client address
    rate_burst: int = env("RATE_BURST", 10)
    answer_hours: float = env("ANSWER_HOURS", 24.0)  # how long an answer stays in the cache; 0 turns it off
    trace_days: float = env("TRACE_DAYS", 7.0)

    min_relevance: float = env("MIN_RELEVANCE", 0.0)  # both thresholds were chosen in Visa-Rules-Citation-RAG
    min_support: float = env("MIN_SUPPORT", 0.6)

    @property
    def model_name(self) -> str:
        return self.model or {"ollama": LOCAL_MODEL, "anthropic": "claude-opus-5-6"}.get(self.provider, "")

    def cost(self, tokens_in: int, tokens_out: int) -> float | None:
        """None: unknown, because a hosted model is used and nobody has entered its prices."""
        if self.provider != "ollama" and not (self.price_in or self.price_out):
            return None
        return (tokens_in * self.price_in + tokens_out * self.price_out) / 1e6
