"""From a question to a stream of checked sentences.

    cache -> same question already being answered? -> search -> model -> check each sentence -> cache, trace

A question that misses the cache becomes a Job in its own task. Readers only follow the job, so a reader who
leaves does not break the answer for the others, and equal questions at the same time cost one model call.
"""

import asyncio
import hashlib
import re
import time
import uuid
from collections.abc import AsyncIterator

from .config import Settings, cost
from .corpus import Chunk
from .ground import claim, ground, sentences, source_of
from .guard import Breaker
from .models import SYSTEM, Draft
from .store import Store, Trace, answer_key

Event = tuple[str, dict]  # ("sources" | "claim" | "done", data)

NOT_FOUND = "Not found in the documents."
FALLBACK = "The language model is not answering right now. This passage of the documents fits the question best:"
PARTIAL = "The answer broke off here. The sentences above are checked, but there may be more to say."
DISCLAIMER = "Rules and amounts change: check the linked source before you act on it."
SPECIAL_TOKENS = re.compile(r"<\|.*?\|>")


class Job:
    """The events of one answer: kept, so that a reader can join late and still see everything."""

    def __init__(self, trace: Trace):
        self.trace = trace
        self.events: list[Event] = []
        self.finished = False
        self.news = asyncio.Event()

    def emit(self, name: str, data: dict) -> None:
        self.events.append((name, data))
        self.finished = name == "done"
        self.news.set()
        self.news = asyncio.Event()

    async def read(self) -> AsyncIterator[Event]:
        position = 0
        while True:
            news = self.news
            while position < len(self.events):
                yield self.events[position]
                position += 1
            if self.finished:
                return
            await news.wait()


class Service:
    def __init__(self, settings: Settings, search, model, store: Store, documents: str = ""):
        self.settings, self.search, self.model, self.store = settings, search, model, store
        self.slots = asyncio.Semaphore(settings.model_slots)
        self.waiting = 0
        self.breaker = Breaker(settings.failures_to_pause, settings.pause_seconds)
        self.jobs: dict[str, Job] = {}
        self.tasks: set[asyncio.Task] = set()
        # An answer is only reused while the documents, the model, the prompt and the thresholds are the same.
        parts = documents, model.name, SYSTEM, str(settings.min_relevance), str(settings.min_support)
        self.version = hashlib.sha256("\0".join(parts).encode()).hexdigest()

    async def ask(self, question: str) -> AsyncIterator[Event]:
        started = time.perf_counter()
        question = SPECIAL_TOKENS.sub("", question).strip()  # a reader must not be able to forge a source
        key = answer_key(question, self.version)
        trace = Trace(uuid.uuid4().hex[:12], question, model=self.model.name)

        if payload := self.store.cached(key):
            trace.cache = "hit"
            for event in self._replay(payload, trace, started):
                yield event
            return
        if job := self.jobs.get(key):
            trace.cache = "shared"
            async for name, data in job.read():
                if name == "done":
                    yield self._replay(data, trace, started)[-1]
                else:
                    yield name, data | {"trace_id": trace.id} if name == "sources" else data
            return

        job = self.jobs[key] = Job(trace)
        task = asyncio.create_task(self._work(job, key, started))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        async for event in job.read():
            yield event

    def _replay(self, payload: dict, trace: Trace, started: float) -> list[Event]:
        """The events of an answer that already exists, under a trace of their own."""
        trace.copied_from, trace.status, trace.reason = (
            payload["trace_id"],
            payload["status"],
            payload["reason"],
        )
        trace.answer = payload["answer"]
        trace.ms_total = since(started)
        self.store.write(trace)
        payload = payload | {"trace_id": trace.id, "usage": usage(trace)}
        return [
            ("sources", {"trace_id": trace.id, "sources": payload["sources"]}),
            *(("claim", c) for c in payload["claims"]),
            ("done", payload),
        ]

    async def _work(self, job: Job, key: str, started: float) -> None:
        trace, claims, sources = job.trace, [], []
        try:
            hits = await asyncio.to_thread(self.search, trace.question)
            trace.ms_search = since(started)
            trace.pieces = [(chunk.id, round(score, 3)) for chunk, score in hits]
            sources = [source_of(chunk) for chunk, _ in hits]
            job.emit("sources", {"trace_id": trace.id, "sources": sources})
            if hits[0][1] < self.settings.min_relevance:
                trace.status, trace.reason = "not_found", "low_relevance"
            else:
                await self._write(job, [chunk for chunk, _ in hits], claims, started)
        except asyncio.CancelledError:
            trace.status, trace.reason = "error", "shutdown"
            raise
        except Exception as error:  # a fault of ours, not of the model: say so, and keep it in the trace
            trace.status, trace.reason, trace.error = "error", "internal", f"{type(error).__name__}: {error}"
        finally:
            text = " ".join(c["text"] for c in claims)
            trace.answer = {
                "answered": text,
                "partial": f"{text} {PARTIAL}",
                "fallback": FALLBACK,
                "not_found": NOT_FOUND,
            }.get(trace.status, "Something went wrong.")
            trace.cost_usd = cost(trace.model, trace.tokens_in, trace.tokens_out)
            trace.ms_total = since(started)
            payload = {
                "trace_id": trace.id,
                "status": trace.status,
                "reason": trace.reason,
                "answer": trace.answer,
                "claims": claims,
                "sources": sources,
                "disclaimer": DISCLAIMER,
                "usage": usage(trace),
            }
            if trace.status in ("answered", "not_found"):  # an outage must not outlive itself in the cache
                self.store.remember(key, payload)
            self.store.write(trace)
            self.jobs.pop(key, None)
            job.emit("done", payload)

    async def _write(self, job: Job, chunks: list[Chunk], claims: list[dict], started: float) -> None:
        """Let the model draft, and pass on each sentence once it is complete and a source supports it."""
        trace, texts = job.trace, [chunk.indexed for chunk in chunks]
        if not self.breaker.allows():
            return self._fall_back(job, chunks[0], claims, "model_paused")
        if self.waiting >= self.settings.model_queue + self.settings.model_slots:
            return self._fall_back(job, chunks[0], claims, "busy")

        self.waiting += 1
        try:
            async with asyncio.timeout(self.settings.queue_seconds):
                await self.slots.acquire()
        except TimeoutError:
            self.waiting -= 1
            return self._fall_back(job, chunks[0], claims, "busy")

        trace.ms_queue = round(since(started) - trace.ms_search, 1)
        trace.prompt = self.model.messages(trace.question, texts)
        draft, checked = Draft(), 0
        try:
            async with asyncio.timeout(self.settings.model_seconds):
                async for draft in self.model.draft(trace.question, texts):  # noqa: B007
                    if draft.abstained:
                        continue
                    complete = sentences(draft.answer)[:-1]  # the last one may still grow
                    self._check(job, complete[checked:], chunks, claims, draft, started)
                    checked = max(checked, len(complete))
                if not draft.abstained:
                    self._check(job, sentences(draft.answer)[checked:], chunks, claims, draft, started)
            self.breaker.succeeded()
        except Exception as error:
            self.breaker.failed()
            trace.error = f"{type(error).__name__}: {error}"[:300]
            reason = "model_slow" if isinstance(error, TimeoutError) else "model_error"
            return self._fall_back(job, chunks[0], claims, reason)
        finally:
            self.slots.release()
            self.waiting -= 1
            trace.draft, trace.tokens_in, trace.tokens_out = draft.written, draft.tokens_in, draft.tokens_out
        if claims:
            trace.status = "answered"
        else:
            trace.status = "not_found"
            trace.reason = "model_abstained" if draft.abstained else "not_supported"

    def _check(self, job, new: list[str], chunks, claims: list[dict], draft: Draft, started: float) -> None:
        for sentence in new:
            supported = ground(sentence, job.trace.question, chunks, draft.cited, self.settings.min_support)
            if supported:
                job.trace.ms_first = job.trace.ms_first or since(started)
                claims.append(supported)
                job.emit("claim", supported)

    def _fall_back(self, job: Job, best: Chunk, claims: list[dict], reason: str) -> None:
        """Without the model the search still works: show the best passage instead of an error."""
        job.trace.reason = reason
        if claims:
            job.trace.status = "partial"
            return
        job.trace.status = "fallback"
        claims.append(claim("", [best.text], best))
        job.emit("claim", claims[0])

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.store.close()


def usage(trace: Trace) -> dict:
    return {
        "cache": trace.cache,
        "model": trace.model,
        "tokens_in": trace.tokens_in,
        "tokens_out": trace.tokens_out,
        "cost_usd": trace.cost_usd,
        "ms_first": trace.ms_first,
        "ms_total": trace.ms_total,
    }


def since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
