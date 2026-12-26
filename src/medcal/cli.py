"""medcal pilot | run | score"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .evaluate import SAMPLES, features, report, tables
from .llm import Asker
from .questions import SETS, read, split

ROOT = Path(__file__).resolve().parents[2]
SIZES = {"calibration": 300, "test": 300, "harder": 300, "no_answer": 150}
CASSETTE = ROOT / "evals/replies.jsonl"


def load() -> dict[str, list[dict]]:
    return split(read(ROOT / "data/raw/medqa_test.jsonl", "medqa"), read(ROOT / "data/raw/medxpertqa_text_test.jsonl", "medxpert"), SIZES)


def collect(asker: Asker, questions: list[dict], budget: float) -> None:
    """Calls run in blocks, and spending is checked between blocks."""
    jobs = [(q, "haiku", s) for q in questions for s in range(SAMPLES)] + [(q, "sonnet", 0) for q in questions]
    jobs = [j for j in jobs if asker.key(*j) not in asker.saved]
    start = sum(r["cost_usd"] for r in asker.saved.values())
    with ThreadPoolExecutor(20) as pool:
        for i in range(0, len(jobs), 480):
            list(pool.map(lambda j: asker.ask(*j), jobs[i:i + 480]))
            spent = sum(r["cost_usd"] for r in asker.saved.values()) - start
            print(f"{min(i + 480, len(jobs))}/{len(jobs)} calls, ${spent:.3f}", flush=True)
            if spent > budget:
                raise SystemExit(f"stopped: spent more than ${budget}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["pilot", "run", "score"])
    p.add_argument("--budget", type=float, default=4.0, help="stop after spending this many dollars")
    a = p.parse_args()
    sets = load()
    if a.command == "pilot":  # calibration questions only, to check cost before the full run
        collect(Asker(CASSETTE, live=True), sets["calibration"][:10], a.budget)
    elif a.command == "run":
        collect(Asker(CASSETTE, live=True), [q for s in SETS for q in sets[s]], a.budget)
    else:
        asker = Asker(CASSETTE)
        rep = report({s: features(sets[s], asker) for s in SETS})
        (ROOT / "evals/results.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
        print(tables(rep))


if __name__ == "__main__":
    main()
