"""A stand-in for a model server, whose behaviour can be switched while the service runs.

    uv run python evals/standin.py 9000        then: curl -X POST localhost:9000/mode/hang

It speaks the streaming formats of OpenAI and Claude. In the mode "ok" it answers with the first sentences of the
first source, so its answers pass the source check and any difference in a measurement comes from the service.
"""

import asyncio
import json
import re
import sys

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

MODES = {
    "ok": "answers",
    "error": "replies with HTTP 500",
    "hang": "accepts the question and never answers",
    "cut": "breaks the connection in the middle of the second sentence",
    "invent": "states an amount that is in no source",
    "abstain": "says that the sources do not answer the question",
}


def create_standin(word_seconds: float = 0.0) -> FastAPI:
    app = FastAPI()
    app.state.mode, app.state.calls, app.state.word_seconds = "ok", 0, word_seconds

    @app.post("/mode/{mode}")
    async def switch(mode: str) -> str:
        if mode not in MODES:
            raise HTTPException(404)
        app.state.mode = mode
        return MODES[mode]

    @app.get("/calls")
    async def calls() -> int:
        return app.state.calls

    async def words(messages: list[dict]):
        """The answer word by word, in the current mode."""
        mode = app.state.mode
        if mode == "hang":
            await asyncio.sleep(3600)
        source = re.search(r"\[1\] [^\n]*\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)", messages[-1]["content"], re.S)[1]
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", source)
        text = {"invent": "The fee is £987,654.", "abstain": "UNANSWERABLE"}.get(mode, " ".join(sentences[:3]))
        for n, word in enumerate(re.findall(r"\S+\s*", text)):
            if mode == "cut" and n == len(sentences[0].split()) + 2:
                raise ConnectionResetError("cut on purpose")
            await asyncio.sleep(app.state.word_seconds)
            yield word

    def count() -> None:
        app.state.calls += 1
        if app.state.mode == "error":
            raise HTTPException(500, "broken on purpose")

    @app.post("/v1/chat/completions")
    async def openai_format(request: Request) -> StreamingResponse:
        count()
        messages = (await request.json())["messages"]

        async def stream():
            def part(**fields) -> str:
                head = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "stand-in"}
                return f"data: {json.dumps(head | {'choices': []} | fields)}\n\n"

            n = 0
            async for word in words(messages):
                n += 1
                yield part(choices=[{"index": 0, "delta": {"content": word}, "finish_reason": None}])
            yield part(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
            size = sum(len(m["content"].split()) for m in messages)
            yield part(usage={"prompt_tokens": size, "completion_tokens": n, "total_tokens": size + n})
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def claude_format(request: Request) -> StreamingResponse:
        count()
        body = await request.json()

        async def stream():
            def event(kind: str, **fields) -> str:
                return f"event: {kind}\ndata: {json.dumps({'type': kind} | fields)}\n\n"

            message = {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [],
            }
            message |= {"stop_reason": None, "stop_sequence": None}
            size = len(body["system"].split()) + sum(len(m["content"].split()) for m in body["messages"])
            yield event("message_start", message=message | {"usage": {"input_tokens": size, "output_tokens": 1}})
            yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
            n = 0
            async for word in words(body["messages"]):
                n += 1
                yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": word})
            yield event("content_block_stop", index=0)
            delta = {"stop_reason": "end_turn", "stop_sequence": None}
            yield event("message_delta", delta=delta, usage={"output_tokens": n})
            yield event("message_stop")

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


if __name__ == "__main__":
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    uvicorn.run(create_standin(speed), port=int(sys.argv[1]), log_level="critical")
