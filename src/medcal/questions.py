"""Question sets. Raw files are read from data/raw and are not kept in the repo.

calibration  MedQA questions, used to fit and to choose thresholds
test         different MedQA questions
harder       MedXpertQA: specialist level, up to ten options
no_answer    the test questions again with the correct option removed, so every answer is wrong
"""

from __future__ import annotations

import json
import random
from pathlib import Path

LETTERS = "ABCDEFGHIJKLMNOP"
SETS = ("calibration", "test", "harder", "no_answer")


def read(path: Path, source: str) -> list[dict]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        r = json.loads(line)
        answer = r.get("answer_idx") or r.get("label")
        if answer not in r["options"]:
            raise ValueError(f"{source} line {i + 1}: answer {answer!r} is not one of the options")
        text = r["question"].split("\nAnswer Choices:")[0].strip()  # MedXpertQA repeats the options in the question
        rows.append({"id": f"{source}-{i:04d}", "question": text, "options": r["options"], "answer": answer})
    return rows


def without_answer(q: dict) -> dict:
    left = [t for k, t in q["options"].items() if k != q["answer"]]
    return {"id": q["id"] + "-x", "question": q["question"], "options": dict(zip(LETTERS, left)), "answer": None}


def split(medqa: list[dict], hard: list[dict], n: dict[str, int], seed: int = 7) -> dict[str, list[dict]]:
    # Repeated question texts are dropped so none can sit on both sides of the split.
    unique = list({q["question"]: q for q in medqa}.values())
    rng = random.Random(seed)
    picked = rng.sample(unique, n["calibration"] + n["test"])
    test = picked[n["calibration"]:]
    return {"calibration": picked[: n["calibration"]], "test": test, "harder": rng.sample(hard, n["harder"]),
            "no_answer": [without_answer(q) for q in test[: n["no_answer"]]]}


def prompt(q: dict) -> str:
    return q["question"] + "\n\n" + "\n".join(f"{k}. {t}" for k, t in q["options"].items())
