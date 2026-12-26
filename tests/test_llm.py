from types import SimpleNamespace as NS

import pytest

from medcal.llm import NONE_FIT, Asker, Reply

Q = {"id": "q-1", "question": "Q?", "options": {"A": "x", "B": "y"}, "answer": "A"}


def asker(tmp_path, replies):
    a = Asker(tmp_path / "r.jsonl", live=True)
    usage = NS(input_tokens=1_000_000, output_tokens=0)
    a.client = NS(beta=NS(messages=NS(parse=lambda **k: NS(parsed_output=replies.pop(0), usage=usage))))
    return a


def test_reply_is_recorded_and_replayed(tmp_path):
    a = asker(tmp_path, [Reply(answer="b.", confidence=80)])
    assert (a.ask(Q, "haiku")["answer"], a.ask(Q, "haiku")["confidence"]) == ("B", 0.8)
    assert Asker(tmp_path / "r.jsonl").ask(Q, "haiku")["answer"] == "B"
    with pytest.raises(KeyError):
        Asker(tmp_path / "r.jsonl").ask(Q, "sonnet")


def test_unlisted_letter_is_kept_not_retried(tmp_path):
    left = [Reply(answer="D", confidence=85), Reply(answer="A", confidence=99)]
    assert asker(tmp_path, left).ask(Q, "haiku")["answer"] == NONE_FIT and len(left) == 1


def test_running_out_of_room_declines_and_counts_every_attempt(tmp_path):
    r = asker(tmp_path, [None, None]).ask(Q, "haiku")
    assert r["no_reply"] and r["answer"] == NONE_FIT and r["cost_usd"] == pytest.approx(0.20)
