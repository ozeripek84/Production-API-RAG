# Production-API-RAG

A question-answering demo is easy; keeping one useful while the model is slow, wrong, down or flooded with questions is
the actual work. This service answers questions from official documents and is built for that second part: readers see
only sentences that a source supports, and when the model fails they get the best passage instead of an error.

*Independent portfolio work with public documents; nothing here is a system or data of an employer.* The documents, the
search and the source check come from my project
[Visa-Rules-Citation-RAG](https://github.com/ozeripek84/Visa-Rules-Citation-RAG), which measures how good the answers
are. This one is about running it.

```mermaid
flowchart LR
    Q[Question] --> L{Rate limit}
    L -->|too many| R[429, come back in n s]
    L --> C{Answered before,<br/>or being answered?}
    C -->|yes| A
    C -->|no| S[Search] --> P{Model working,<br/>queue not full?}
    P -->|yes| M[Model writes] --> G{Does a source<br/>support the sentence?}
    P -->|no| F[Best passage]
    M -->|fails| F
    G -->|yes| A[Sentence with<br/>quote and link]
    G -->|no| N[Not shown]
    A & F & N & R --> T[(Trace)] --> D[Dashboard]
```

![The dashboard after the test run](docs/dashboard.png)

*The dashboard after the test run below: {{quality.second_time.dashboard.questions}} questions, each asked twice.*

## Results

All numbers were measured on a GitHub Actions machine ({{quality.summary.machine}}), started with one click
([measure.yml](.github/workflows/measure.yml)).

### When things go wrong

Real service and real search; a stand-in plays the model, because it can be told to fail.

| What happens | What readers get | Same thing without the protection |
|---|---|---|
| The model is down, {{operate.model_down.asked}} questions | {{operate.model_down.fallback}} get a passage, the right one in {{operate.model_down.right_passage_shown}} cases; {{operate.model_down.http_errors}} errors | |
| The model hangs, {{operate.model_hangs.asked}} questions | {{operate.model_hangs.fallback}} passages in {{operate.model_hangs.seconds_for_all}} s: after 3 failures it is left alone for a while | {{operate.model_hangs_without_pause.seconds_for_all}} s, everyone waits |
| The answer breaks off, {{operate.stream_cut.asked}} questions | {{operate.stream_cut.partial}} keep the sentences that were already checked, {{operate.stream_cut.fallback}} get a passage | |
| The model invents an amount, {{operate.invented_amount.asked}} questions | {{operate.invented_amount.not_found}} times "not found"; the amount is only in the trace | |
| 20 readers ask the same at once | {{operate.burst_of_equal.answered}} answers from {{operate.burst_of_equal.model_calls}} model call | |
| 20 readers ask different things at once | {{operate.burst_of_different.answered}} answers, {{operate.burst_of_different.fallback}} passages because the queue is full | |
| One reader sends 50 questions at once | {{operate.rate_limit.answered}} answered, {{operate.rate_limit.refused_429}} refused with a time to come back | {{operate.rate_limit_off.answered}} answered |
| The model comes back | answers again after {{operate.recovery.seconds_until_answers}} s (pause set to 3 s) | |

CI repeats these on every change and fails if a protection stops working.

### Speed and cost with the real model

The model is small (0.6B parameters) and runs on the processor. {{quality.summary.answerable}} questions with an answer
in the documents and {{quality.summary.unanswerable}} without one, asked twice.

| | First time | Second time, from the cache |
|---|---|---|
| Half of the answers are complete within | {{quality.summary.ms_complete.p50|s}} | {{quality.second_time.ms_complete.p50}} ms |
| 95% are complete within | {{quality.summary.ms_complete.p95|s}} | {{quality.second_time.ms_complete.p95}} ms |
| Tokens read and written, middle question | {{quality.summary.tokens_in_median}} + {{quality.summary.tokens_out_median}} | 0 |

The times depend on the machine: the same run on another GitHub machine took
{{quality_earlier.summary.ms_complete.p50|s}} and {{quality_earlier.summary.ms_complete.p95|s}} instead of the first
two numbers. The list of sources is there after {{quality.summary.ms_sources.p50|s}}, the first checked sentence after
{{quality.summary.ms_first_sentence.p50|s}}. So streaming gains little with this model: it reasons first and then
writes one short answer. The local model costs nothing per question; with a hosted one, enter its two prices
(`PRICE_IN`, `PRICE_OUT`) and every trace and the dashboard show the cost.

### Does it still answer well?

| | Pieces of 110 words | **220 words (used)** | 440 words | Passages mixed up on purpose |
|---|---|---|---|---|
| Right, of {{quality.summary.answerable}} | {{pieces_110.summary.correct}} | {{quality.summary.correct}} | {{pieces_440.summary.correct}} | {{shuffled.summary.correct}} |
| Wrong | {{pieces_110.summary.wrong}} | {{quality.summary.wrong}} | {{pieces_440.summary.wrong}} | {{shuffled.summary.wrong}} |
| Invented, of {{quality.summary.unanswerable}} without an answer | {{pieces_110.summary.invented}} | {{quality.summary.invented}} | {{pieces_440.summary.invented}} | {{shuffled.summary.invented}} |
| Tokens read per question | {{pieces_110.summary.tokens_in_median}} | {{quality.summary.tokens_in_median}} | {{pieces_440.summary.tokens_in_median}} | {{shuffled.summary.tokens_in_median}} |

The three sizes answer about equally well. The model is not steady enough to say more: between two runs of the same
setting {{two_runs.changed}} of {{two_runs.questions}} questions changed between right and not right, while the total of right answers was
{{quality_earlier.summary.correct}} and {{quality.summary.correct}}. Smaller pieces do it with fewer tokens to read, so 110 is the first thing I would change. I kept 220, because the
thresholds of the source check were chosen with it; `PIECE_WORDS=110` switches. Times are missing here on purpose: each
column ran on its own machine, and the same setting took {{quality.summary.ms_complete.p50|s}} on one and
{{quality_earlier.summary.ms_complete.p50|s}} on another. The last column is a check on the
measurement: with the passages of an unrelated question almost nothing may stay right.

**Quality gate.** On every change CI starts the containers, asks 26 of the questions and stops the change if fewer than
17 of 20 are right, if more than one answer is invented, or if the answers are worse than the stored ones beyond
chance. [Evaluation-Dashboard-RAG](https://github.com/ozeripek84/Evaluation-Dashboard-RAG) counts and compares them.
The first run had 19 right; the gap is there because the same model can tip over in a few questions from one run to
the next. [Pull request 1](https://github.com/ozeripek84/Production-API-RAG/pull/1)
shows the gate at work: it removes the special prompt format of the local model, which looks like a clean-up. All unit
tests passed; the gate found {{gate_demo.summary.correct}} of {{gate_demo.summary.answerable}} right and
{{gate_demo.summary.invented}} invented, and [CI turned red]({{gate_demo.run}}).

## Run it

```bash
git clone https://github.com/ozeripek84/Production-API-RAG.git && cd Production-API-RAG
docker compose up          # the first start downloads the model (434 MB)
```

Then open <http://localhost:8000>, and <http://localhost:8000/dashboard> for the numbers. From a terminal:

```bash
curl -N localhost:8000/ask/stream -H 'Content-Type: application/json' -d '{"question": "Can I get an EU Blue Card in Denmark?"}'
docker compose exec api uv run rag-api trace last      # passages, prompt, everything the model wrote, tokens, times
```

Without Docker: `ollama create grounded-occ -f Modelfile`, then `uv run rag-api serve`. The failure table needs no model
at all: `uv run python evals/operate.py`.

## Bring your own model

No key is in this repository, and none is needed: the default is the free local model. For another one, copy
`.env.example` to `.env` and fill in one of these; `docker compose` and `uv run` both read it.

```bash
# another local model in Ollama
LLM_PROVIDER=ollama
LLM_MODEL=<model name>

# OpenAI, or any service or server that speaks its format
LLM_PROVIDER=openai
LLM_MODEL=<model name>
OPENAI_BASE_URL=https://<host>/v1
OPENAI_API_KEY=<your key>

# Anthropic
LLM_PROVIDER=anthropic
LLM_MODEL=<model name>
ANTHROPIC_API_KEY=<your key>
```

The tables were measured with `{{quality.summary.model}}`, which is OCC-RAG-0.6B with the settings in
[Modelfile](Modelfile). `uv run python evals/quality.py` measures yours. The hosted ways are tested against a stand-in
server; no hosted model was measured. With a hosted model, `docker compose up --no-deps api` leaves the local one out.

## Design decisions, and what did not work

- **Only checked sentences are streamed.** Sending words as the model writes them looks faster, but then a wrong amount
  is on the screen before it can be checked. The price is that readers wait for whole sentences.
- **Similar questions do not share an answer.** With the usual similarity search in front of the cache, a limit of 0.90
  would catch {{similar_questions.limits.limit_90.paraphrases_reused_rightly}} of
  {{similar_questions.paraphrases}} paraphrases, and give
  {{similar_questions.limits.limit_90.other_questions_given_a_wrong_answer}} of {{similar_questions.questions}} questions
  the answer to another one. At 0.95 nothing goes wrong, and
  {{similar_questions.limits.limit_95.paraphrases_reused_rightly}} paraphrase is caught. So only capitals, spaces and the
  final question mark are ignored.
- **An outage is not cached.** Passages and broken answers are never stored, otherwise they would outlive the outage.
- **A new Ollama version broke every answer.** It leaves out the marks between the model's reasoning and its answer, so
  the service found no answer and said "not found", politely and wrongly. All tests with the stand-in passed; the first
  question to the real container failed. That is why the gate uses the real model.
- **Traces were lost in a crowd.** The rate limit ran in another thread and wrote to the database at the same time.
  The burst test showed 50 traces for 51 questions. Now one thread writes, and a second one gets an error.
- **A reader could wait for ever** if saving the answer failed. I found this by breaking the code on purpose to see
  whether the tests notice. Now a damaged database costs the cache and the trace, not the answer.
- **SQLite instead of Redis, Prometheus and Grafana.** One process and one file are enough for one machine. The dashboard
  is computed from the traces, and the test run compares it with what the readers saw (equal:
  {{quality.second_time.dashboard_agrees}}).
- **Traces hold questions, so they are treated as private.** E-mail addresses, phone and document numbers are masked,
  traces are deleted after 7 days, and no web page shows their text.

## Limits

- Not measured: real visitors, days of operation, more than one process, any hosted model. The service is not deployed
  anywhere; it is made to start with one command.
- The rate limit and the queue live in memory: with two processes each has its own. Behind a proxy all readers look like
  one unless the proxy's address is trusted.
- There is no login. Put the service behind something that has one before others can reach it.
- Masking finds patterns. A name in a question is stored in the trace for 7 days.
- The source check compares words and numbers. It cannot see a right number from the wrong row of a table.
- The questions were written with an AI assistant, as was the program, and no expert checked the answers. This is not
  legal advice.

## Data and licences

23 pages, copied on 2026-12-24, each with its address, licence and date in `data/corpus`: GOV.UK
([Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)), the Dutch
immigration service IND ([reuse allowed with source](https://ind.nl/en/proclaimer)) and the European Commission
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Contains public sector information licensed under the Open
Government Licence v3.0. The project is not affiliated with these authorities. Models: OCC-RAG-0.6B (MIT),
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) and
[ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0). Code: [MIT](LICENSE).
