"""Would it be safe to reuse an answer for a question that is only similar? (It is not: see the README.)

    uv run python evals/similar_questions.py

For each limit: how many paraphrases would find their own stored question, and how many questions would get the
stored answer of a different question. The paraphrases were written before this was measured.
"""

import numpy as np
from common import lines, write

from rag_api.config import Settings
from rag_api.corpus import load
from rag_api.search import Search


def main() -> None:
    settings = Settings()
    search = Search(load(settings.corpus)[:1], settings.cache_dir, settings.embed_threads)
    questions, paraphrases = lines("questions.jsonl"), lines("paraphrases.jsonl")
    ids = [q["id"] for q in questions]
    stored = np.array([search.question_vector(q["question"]) for q in questions])
    asked = np.array([search.question_vector(p["question"]) for p in paraphrases])

    nearest = (asked @ stored.T).argmax(axis=1), (asked @ stored.T).max(axis=1)
    own = np.array([ids[i] == p["of"] for i, p in zip(nearest[0], paraphrases, strict=True)])
    others = stored @ stored.T - 2 * np.eye(len(ids))  # each question against all the others

    limits = [0.80, 0.85, 0.90, 0.95, 0.98]
    a, b = np.unravel_index(others.argmax(), others.shape)
    result = {
        "paraphrases": len(paraphrases),
        "questions": len(questions),
        "limits": {
            f"limit_{limit * 100:.0f}": {
                "limit": limit,
                "paraphrases_reused_rightly": int((own & (nearest[1] >= limit)).sum()),
                "paraphrases_given_a_wrong_answer": int((~own & (nearest[1] >= limit)).sum()),
                "other_questions_given_a_wrong_answer": int((others.max(axis=1) >= limit).sum()),
            }
            for limit in limits
        },
        "closest_different_pair": {
            "similarity": round(float(others.max()), 3),
            "one": questions[a]["question"],
            "other": questions[b]["question"],
            "answers": [questions[a]["reference"], questions[b]["reference"]],
        },
    }
    write("similar_questions.json", result)
    print(result)


if __name__ == "__main__":
    main()
