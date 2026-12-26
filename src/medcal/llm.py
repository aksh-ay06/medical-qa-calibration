"""Asks Claude for an answer and a confidence. Every reply is recorded, so scoring can be repeated without a key."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from pydantic import BaseModel, Field

from .questions import prompt

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}  # USD per million tokens, in and out
SYSTEM = (Path(__file__).resolve().parents[2] / "prompts/answer_v1.md").read_text(encoding="utf-8")
NONE_FIT = "none"


class Reply(BaseModel):
    answer: str = Field(description="Letter of the chosen option")
    confidence: float = Field(description="Probability from 0 to 100 that the answer is correct")


class Asker:
    def __init__(self, cassette: Path, live: bool = False):
        self.path, self.live, self.lock, self.client = cassette, live, threading.Lock(), None
        lines = cassette.read_text(encoding="utf-8").splitlines() if cassette.exists() else []
        self.saved = {r["key"]: r for r in map(json.loads, lines)}

    def key(self, q: dict, model: str, sample: int) -> str:
        return hashlib.sha256(json.dumps([MODELS[model], SYSTEM, prompt(q), sample]).encode()).hexdigest()[:20]

    def ask(self, q: dict, model: str, sample: int = 0) -> dict:
        key = self.key(q, model, sample)
        if key not in self.saved:
            if not self.live:
                raise KeyError(f"no recorded reply for {q['id']} ({model}, sample {sample})")
            self._record(key, q, model, sample)
        return self.saved[key]

    def _record(self, key: str, q: dict, model: str, sample: int) -> None:
        with self.lock:
            if self.client is None:
                import anthropic

                self.client = anthropic.Anthropic(max_retries=10, timeout=240)
        # Hard questions sometimes need more room to think. Every attempt is paid for, so every attempt is counted.
        (pi, po), cost, letter, confidence, no_reply = PRICES[MODELS[model]], 0.0, NONE_FIT, 0.0, True
        for limit in (4000, 16000):
            r = self.client.beta.messages.parse(model=MODELS[model], max_tokens=limit, system=SYSTEM, output_format=Reply,
                                                output_config={"effort": "low"}, messages=[{"role": "user", "content": prompt(q)}])
            cost += (r.usage.input_tokens * pi + r.usage.output_tokens * po) / 1e6
            out = r.parsed_output
            if out and 0 <= out.confidence <= 100:
                # A letter that is not on the list means the model thinks no listed option fits. It is kept, not retried.
                letter = out.answer.strip().strip(".").upper()[:1]
                letter = letter if letter in q["options"] else NONE_FIT
                confidence, no_reply = out.confidence / 100, False
                break
        rec = {"key": key, "id": q["id"], "model": model, "sample": sample, "answer": letter, "confidence": confidence, "cost_usd": cost}
        if no_reply:
            rec["no_reply"] = True  # ran out of room: counts as declining
        with self.lock:
            self.saved[key] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
