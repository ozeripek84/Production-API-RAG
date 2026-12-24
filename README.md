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

*The dashboard after the test run below: 156 questions, each asked twice.*

## Results

All numbers were measured on a GitHub Actions machine (Linux x86_64, 4 cores), started with one click
([measure.yml](.github/workflows/measure.yml)).

### When things go wrong

Real service and real search; a stand-in plays the model, because it can be told to fail.

| What happens | What readers get | Same thing without the protection |
|---|---|---|
| The model is down, 58 questions | 58 get a passage, the right one in 52 cases; 0 errors | |
| The model hangs, 12 questions | 12 passages in 10.9 s: after 3 failures it is left alone for a while | 38.0 s, everyone waits |
| The answer breaks off, 12 questions | 9 keep the sentences that were already checked, 3 get a passage | |
| The model invents an amount, 12 questions | 12 times "not found"; the amount is only in the trace | |
| 20 readers ask the same at once | 20 answers from 1 model call | |
| 20 readers ask different things at once | 9 answers, 11 passages because the queue is full | |
| One reader sends 50 questions at once | 9 answered, 41 refused with a time to come back | 50 answered |
| The model comes back | answers again after 3.9 s (pause set to 3 s) | |

CI repeats these on every change and fails if a protection stops working.

### Speed and cost with the real model

The model is small (0.6B parameters) and runs on the processor. 58 questions with an answer
in the documents and 20 without one, asked twice.

| | First time | Second time, from the cache |
|---|---|---|
| Half of the answers are complete within | 8.5 s | 0.7 ms |
| 95% are complete within | 18.9 s | 0.9 ms |
| Tokens read and written, middle question | 898 + 283 | 0 |

The times depend on the machine: the same run on another GitHub machine took
15.0 s and 33.5 s instead of the first
two numbers. The list of sources is there after 0.2 s, the first checked sentence after
8.2 s. So streaming gains little with this model: it reasons first and then
writes one short answer. The local model costs nothing per question; with a hosted one, enter its two prices
(`PRICE_IN`, `PRICE_OUT`) and every trace and the dashboard show the cost.

### Does it still answer well?

| | Pieces of 110 words | **220 words (used)** | 440 words | Passages mixed up on purpose |
|---|---|---|---|---|
| Right, of 58 | 48 | 48 | 49 | 2 |
| Wrong | 6 | 4 | 4 | 2 |
| Invented, of 20 without an answer | 0 | 1 | 0 | 0 |
| Tokens read per question | 654 | 898 | 1278 | 896 |

The three sizes answer about equally well. The model is not steady enough to say more: between two runs of the same
setting 7 of 78 questions changed between right and not right, while the total of right answers was
48 and 48. Smaller pieces do it with fewer tokens to read, so 110 is the first thing I would change. I kept 220, because the
thresholds of the source check were chosen with it; `PIECE_WORDS=110` switches. Times are missing here on purpose: each
column ran on its own machine, and the same setting took 8.5 s on one and
15.0 s on another. The last column is a check on the
measurement: with the passages of an unrelated question almost nothing may stay right.

**Quality gate.** On every change CI starts the containers, asks 26 of the questions and stops the change if fewer than
17 of 20 are right, if more than one answer is invented, or if the answers are worse than the stored ones beyond
chance. [Evaluation-Dashboard-RAG](https://github.com/ozeripek84/Evaluation-Dashboard-RAG) counts and compares them.
The first run had 19 right; the gap is there because the same model can tip over in a few questions from one run to
the next. [Pull request 1](https://github.com/ozeripek84/Production-API-RAG/pull/1)
shows the gate at work: it removes the special prompt format of the local model, which looks like a clean-up. All unit
tests passed; the gate found 9 of 20 right and
3 invented, and [CI turned red](https://github.com/ozeripek84/Production-API-RAG/actions/runs/51619655419).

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

The tables were measured with `grounded-occ`, which is OCC-RAG-0.6B with the settings in
[Modelfile](Modelfile). `uv run python evals/quality.py` measures yours. The hosted ways are tested against a stand-in
server; no hosted model was measured. With a hosted model, `docker compose up --no-deps api` leaves the local one out.

## Design decisions, and what did not work

- **Only checked sentences are streamed.** Sending words as the model writes them looks faster, but then a wrong amount
  is on the screen before it can be checked. The price is that readers wait for whole sentences.
- **Similar questions do not share an answer.** With the usual similarity search in front of the cache, a limit of 0.90
  would catch 9 of
  20 paraphrases, and give
  8 of 78 questions
  the answer to another one. At 0.95 nothing goes wrong, and
  1 paraphrase is caught. So only capitals, spaces and the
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
  True).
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
