"""Draws docs/results.png from evals/results.json. Run: uv run --extra chart python docs/chart.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rep = json.loads((ROOT / "evals/results.json").read_text(encoding="utf-8"))
BLUE, RUST, GRAY = "#1F5FA8", "#B4552D", "#6B7280"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
test, hard = rep["sets"]["test"], rep["sets"]["harder"]
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})

left.plot([0, 100], [0, 100], color="#B8BDC4", lw=1, ls="--")
for rows, color, marker, label in ((test, BLUE, "o", "Same kind of question"), (hard, RUST, "s", "Harder questions")):
    b = rows["recalibrated"]["bins"]
    left.plot([100 * x["confidence"] for x in b], [100 * x["accuracy"] for x in b], color=color, marker=marker, ms=6, lw=1.8, label=label)
left.set(title="Haiku's confidence after recalibration", xlabel="Confidence (%)", ylabel="Actually correct (%)", xlim=(0, 102), ylim=(0, 104))
left.text(42, 1.5, "on the dashed line,\nconfidence is honest", color=GRAY, fontsize=9)
left.legend(frameon=False, loc="upper left")

names = {"recalibrated": "Haiku,\nrecalibrated", "combined": "Haiku, all\nsignals", "sonnet": "Sonnet\nalone"}
for i, s in enumerate(names):
    for rows, color, dx in ((test, BLUE, -0.19), (hard, RUST, 0.19)):
        rate = 100 * rows[s]["wrong_answered"] / rows[s]["answered"]
        right.bar(i + dx, rate, 0.36, color=color)
        right.text(i + dx, rate + (3 if 5 < rate < 10 else 1.2), f"{rate:.0f}%", ha="center")
right.plot([-0.5, 2.7], [100 * rep["max_error"]] * 2, color="#111827", lw=1.2, ls="--")
right.text(2.98, 10, "10%\nlimit", ha="right", va="center", fontsize=9)
right.set(title="Wrong answers among those it chose to give", ylabel="Wrong (%)", ylim=(0, 80), xlim=(-0.5, 3.0))
right.set_xticks(range(3), names.values())
for ax in (left, right):
    ax.grid(axis="y", color="#ECEEF1", lw=0.8)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ROOT / "docs/results.png", dpi=140)
