"""One interface over three providers: `draft` yields the answer as it grows.

The model only drafts. What a reader gets to see is decided in ground.py.
"""

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from .config import LOCAL_MODEL, Settings

UNANSWERABLE = "UNANSWERABLE"
SYSTEM = f"""You answer questions using only the numbered sources you are given.
- Use nothing you know from elsewhere. A related fact is not an answer: another country, year or fee does not count.
- If the sources do not state the answer, reply with the single word {UNANSWERABLE}.
- Copy amounts, dates and limits exactly as the source writes them. Do not calculate.
- Include any exception or condition the source attaches to the rule.
- Otherwise answer in one to three plain sentences, without a list and without source numbers."""


class ModelError(RuntimeError):
    """The provider ended the answer in a way that makes it unusable."""


@dataclass
class Draft:
    written: str = ""  # everything, also the reasoning of a model that shows it
    answer: str = ""
    abstained: bool = False
    cited: list[int] = field(default_factory=list)  # 1-based positions in the source list, if the model says so
    tokens_in: int = 0
    tokens_out: int = 0


class Chat:
    """Any OpenAI-compatible server: OpenAI, Azure OpenAI's v1 endpoint, vLLM, Ollama."""

    def __init__(self, settings: Settings) -> None:
        import openai

        local = settings.provider == "ollama"
        self.name = settings.model_name
        self.client = openai.AsyncOpenAI(
            base_url=settings.base_url or ("http://127.0.0.1:11434/v1" if local else None),
            api_key="none" if local else None,  # None: from OPENAI_API_KEY
            timeout=settings.model_seconds + 5,  # service.py keeps the real deadline
            max_retries=1,
        )

    def messages(self, question: str, sources: list[str]) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": numbered(question, sources)},
        ]

    def read(self, draft: Draft) -> None:
        """Find the answer in what the model has written so far."""
        draft.answer, draft.abstained = draft.written, draft.written.lstrip().startswith(UNANSWERABLE)

    async def draft(self, question: str, sources: list[str]) -> AsyncIterator[Draft]:
        stream = await self.client.chat.completions.create(
            model=self.name,
            messages=self.messages(question, sources),
            stream=True,
            stream_options={"include_usage": True},
        )
        draft, ended = Draft(), None
        async with stream:
            async for part in stream:
                if part.usage:
                    draft.tokens_in, draft.tokens_out = part.usage.prompt_tokens, part.usage.completion_tokens
                if part.choices:
                    draft.written += part.choices[0].delta.content or ""
                    ended = part.choices[0].finish_reason or ended
                    self.read(draft)
                    yield draft
        self.check(ended, draft)
        yield draft

    def check(self, ended: str | None, draft: Draft) -> None:
        # A connection that breaks in the middle looks like a normal end, except that no reason is given.
        if ended != "stop" or not draft.written.strip():
            raise ModelError(f"no complete answer: {ended or 'the stream broke off'}")


class LocalOcc(Chat):
    """OCC-RAG-0.6B through Ollama: its own prompt format, and it reasons before it answers.

    Older Ollama versions (0.9) send the marks between the sections, newer ones (0.40) leave them out. Then the
    answer is what follows the line that says ANSWERABLE.
    """

    ANSWER = re.compile(r"<\|answer_start\|>|^ANSWERABLE\s*\n", re.M)

    def messages(self, question: str, sources: list[str]) -> list[dict]:
        prompt = f"<|query_start|>{question}<|query_end|>\n" + "".join(
            f"<|source_start|><|source_id|>{i} {s}<|source_end|>\n" for i, s in enumerate(sources, 1)
        )
        return [{"role": "user", "content": prompt}]

    def read(self, draft: Draft) -> None:
        reasoning, *answer = self.ANSWER.split(draft.written, maxsplit=1)
        draft.answer = answer[0] if answer else ""
        reasoning = reasoning.partition("<|reasoning_start|>")[2].partition("<|reasoning_end|>")[0]
        draft.cited = sorted({int(n) for n in re.findall(r"<\|source_id\|>\s*(\d+)", reasoning)})
        draft.abstained = UNANSWERABLE in draft.written or "not enough information" in draft.answer.lower()

    def check(self, ended: str | None, draft: Draft) -> None:
        if ended is None:
            super().check(ended, draft)
        if not draft.answer.strip():  # this model can loop until it runs out of tokens: no answer
            draft.abstained = True


class Claude:
    def __init__(self, settings: Settings) -> None:
        import anthropic

        self.name = settings.model_name
        self.options = {}
        if not settings.model:  # these options fit the default model; not every model accepts them
            self.options = {
                "output_config": {"effort": "low"},
                "betas": ["server-side-fallback-2026-07-01"],
                "fallbacks": "default",
            }
        self.client = anthropic.AsyncAnthropic(timeout=settings.model_seconds + 5, max_retries=1)

    def messages(self, question: str, sources: list[str]) -> list[dict]:
        return [{"role": "user", "content": numbered(question, sources)}]

    async def draft(self, question: str, sources: list[str]) -> AsyncIterator[Draft]:
        draft = Draft()
        async with self.client.beta.messages.stream(
            model=self.name,
            max_tokens=4000,
            system=SYSTEM,
            messages=self.messages(question, sources),
            **self.options,
        ) as stream:
            async for text in stream.text_stream:
                draft.written = draft.answer = draft.answer + text
                draft.abstained = draft.answer.lstrip().startswith(UNANSWERABLE)
                yield draft
            final = await stream.get_final_message()
        if final.stop_reason != "end_turn" or not draft.answer.strip():
            raise ModelError(f"no complete answer: {final.stop_reason}")
        draft.tokens_in, draft.tokens_out = final.usage.input_tokens, final.usage.output_tokens
        yield draft


def numbered(question: str, sources: list[str]) -> str:
    listing = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(sources, 1))
    return f"Sources:\n\n{listing}\n\nQuestion: {question}"


def connect(settings: Settings) -> Chat | Claude:
    local = LocalOcc if settings.model_name == LOCAL_MODEL else Chat  # any other Ollama model gets the plain prompt
    return {"ollama": local, "openai": Chat, "anthropic": Claude}[settings.provider](settings)
