import json

import numpy as np
import pytest

from medcal.evaluate import SAMPLES, features, report, tables
from medcal.questions import prompt, read, split, without_answer


def question(i, options="ABCD"):
    return {"id": f"q-{i}", "question": f"Question {i}?", "options": {k: f"option {k}{i}" for k in options}, "answer": options[i % len(options)]}


def test_split_has_no_overlap():
    qs = [question(i) for i in range(100)]
    s = split(qs + qs[:20], [question(i) for i in range(100, 150)], {"calibration": 40, "test": 40, "harder": 20, "no_answer": 10})
    assert not {q["question"] for q in s["calibration"]} & {q["question"] for q in s["test"] + s["no_answer"]}
    assert [len(s[k]) for k in s] == [40, 40, 20, 10]


def test_removed_answer_is_really_gone():
    q = question(1)
    x = without_answer(q)
    assert x["answer"] is None and list(x["options"]) == ["A", "B", "C"]
    assert q["options"][q["answer"]] not in prompt(x)


def test_read_both_formats(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text(json.dumps({"question": "Q?", "options": {"A": "x", "B": "y"}, "answer": "y", "answer_idx": "B"}) + "\n"
                 + json.dumps({"question": "R?\nAnswer Choices: (A) x (B) y", "options": {"A": "x", "B": "y"}, "label": "A"}), encoding="utf-8")
    a, b = read(p, "s")
    assert (a["answer"], b["answer"], b["question"]) == ("B", "A", "R?")
    p.write_text(json.dumps({"question": "Q?", "options": {"A": "x"}, "label": "Z"}), encoding="utf-8")
    with pytest.raises(ValueError):
        read(p, "s")


class FakeAsker:
    """Haiku is right 70% of the time and always says 95%. Its repeats and Sonnet reveal when it is guessing."""

    def ask(self, q, model, sample=0):
        rng = np.random.default_rng([int(q["id"].split("-")[1]), q["answer"] is None])
        knows = rng.random() < 0.7 and q["answer"] is not None
        pick = q["answer"] if knows else rng.choice(list(q["options"])) if model == "haiku" and sample == 0 else np.random.default_rng([sample, int(rng.integers(1e9))]).choice(list(q["options"]))
        return {"answer": str(pick), "confidence": 0.95}


def test_report_finds_the_better_signal():
    qs = [question(i) for i in range(900)]
    sets = split(qs[:600], qs[600:], {"calibration": 300, "test": 300, "harder": 300, "no_answer": 150})
    feats = {k: features(v, FakeAsker()) for k, v in sets.items()}
    assert SAMPLES == 5 and not feats["no_answer"]["right"].any()
    rep = report(feats, reps=50)
    test = rep["sets"]["test"]
    assert test["stated"]["ece"] > 0.1 > test["combined"]["ece"]
    assert test["combined"]["auroc"] > 0.9 and test["stated"]["auroc"] == 0.5
    assert rep["thresholds"]["stated"] is None and test["stated"]["answered"] == 0
    assert test["combined"]["answered"] > 100
    assert "no_answer (150 questions)" in tables(rep)


def test_picking_no_listed_option_counts_as_declining():
    class Declines:
        def ask(self, q, model, sample=0):
            return {"answer": "none", "confidence": 0.85}

    f = features([without_answer(question(1))], Declines())
    assert not f["gave"][0] and f["stated"][0] == f["agreement"][0] == f["same"][0] == f["sonnet_stated"][0] == 0
