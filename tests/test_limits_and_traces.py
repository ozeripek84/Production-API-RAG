from conftest import ask, database, trace

from rag_api.guard import RateLimit
from rag_api.store import percentile, summary


def test_rate_limit_rejects_and_says_when_to_come_back(start):
    client = start(rate_burst=2, rate_per_minute=0.001)  # no refill during the test, however slow the machine
    codes = [client.post("/ask", json={"question": "What is the fee?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    refused = client.post("/ask/stream", json={"question": "What is the fee?"})
    assert refused.status_code == 429 and int(refused.headers["Retry-After"]) >= 1
    assert client.get("/stats").json()["rejected"] == 2


def test_rate_limit_is_per_client_and_refills():
    now = [0.0]
    limit = RateLimit(per_minute=60, burst=2, clock=lambda: now[0])
    assert [limit.wait("a") for _ in range(3)] == [0, 0, 1.0]
    assert limit.wait("b") == 0
    now[0] = 1.0
    assert limit.wait("a") == 0 and limit.wait("a") > 0


def test_bad_input(start):
    client = start()
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/ask", json={"question": "?"}).status_code == 422


def test_trace_has_pieces_prompt_tokens_and_cost_but_no_personal_numbers(start):
    client = start()
    question = "I am jo@example.org, passport X1234567, phone +44 7700 900123. What is the standard fee?"
    body = ask(client, question)
    found = trace(client, body["trace_id"])
    assert found["pieces"] == [["doc#0", 5.0], ["doc#1", 4.0]]
    assert "£819" in found["prompt"][-1]["content"] and "What is the standard fee?" in found["prompt"][-1]["content"]
    assert found["tokens_in"] > 0 and "cost_usd" in found
    assert not any(secret in str(found) for secret in ("jo@example.org", "X1234567", "7700"))


def test_stats_show_no_question(start, standin):
    client = start()
    ask(client, "What is the standard fee for my cousin Alexander?")
    ask(client, "What is the standard fee for my cousin Alexander?")
    standin.mode = "error"
    ask(client, "Something else entirely?")
    page = client.get("/stats")
    assert "Alexander" not in page.text and "£819" not in page.text
    stats = page.json()
    assert stats["questions"] == 3 and stats["outcomes"] == {"answered": 2, "fallback": 1}
    assert round(stats["cache_hit_rate"], 3) == round(stats["not_served_by_model_rate"], 3) == 0.333


def test_old_traces_are_deleted(start):
    client = start(trace_days=0.0)
    ask(client, "What is the first fee?")
    ask(client, "What is the second fee?")
    count = database(client).db.execute("SELECT count(*) FROM traces").fetchone()[0]
    assert count == 1


def test_percentile_is_a_measured_value():
    values = [float(n) for n in range(1, 101)]
    assert (percentile(values, 0.5), percentile(values, 0.95), percentile([], 0.5)) == (50.0, 95.0, None)
    assert summary([])["cache_hit_rate"] is None


def test_pages_and_health(start):
    client = start()
    assert client.get("/health").json()["documents"] == 23
    assert "text/html" in client.get("/").headers["content-type"]
    assert "text/html" in client.get("/dashboard").headers["content-type"]
