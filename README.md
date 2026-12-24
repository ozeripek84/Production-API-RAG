*Work in progress: the service runs, the measurements are being made.*

# Production-API-RAG

A question-answering demo is easy; keeping one useful when the model is slow, wrong, down or flooded with questions is
the actual work. This service answers questions from documents and is built for that second part: it streams only
sentences that a source supports, reuses answers, records what happened, limits load, and falls back to the best
passage when the model fails.
