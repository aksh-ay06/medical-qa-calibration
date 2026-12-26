# Does the model know when it's unsure?

This project measures whether an LLM's confidence on medical questions matches how often it is right, and
whether it can answer only when it is likely to be correct.

**On questions like the ones it was tuned on, yes. On harder questions, the same tuning made its confidence
less honest. A threshold set to keep errors under 10% let through 63% wrong answers, with no warning.**

![Left: recalibrated confidence tracks accuracy on familiar questions but not harder ones. Right: error rates against the 10% limit](docs/results.png)

## Results

Claude Haiku 5.5 answers and Claude Sonnet 5.5 is the comparison. Calibration error is the average gap between
confidence and accuracy, so lower is better. "Wrong when answered" covers questions above the confidence threshold.

| Confidence from | Calibration error, similar questions | Calibration error, harder | Wrong when answered, similar | Wrong when answered, harder |
|---|---|---|---|---|
| Haiku, as stated | 0.136 | 0.233 | 23 of 292 (8%) | 149 of 239 (62%) |
| Haiku, recalibrated | **0.021** | **0.412** | 24 of 294 (8%) | 162 of 256 (63%) |
| Agreement across 5 Haiku answers | 0.018 | 0.488 | 25 of 298 (8%) | 187 of 285 (66%) |
| Sonnet gives the same answer | 0.026 | 0.357 | 26 of 300 (9%) | 200 of 300 (67%) |
| Last three combined | 0.031 | 0.332 | 25 of 299 (8%) | 187 of 286 (65%) |
| Sonnet alone, as stated | 0.134 | 0.095 | 13 of 298 (4%) | 137 of 297 (46%) |

Overall accuracy was 91% for Haiku and 95% for Sonnet on similar questions, and 33% and 53% on harder ones.
Confidence intervals and the other metrics are in [evals/results.json](evals/results.json).

**What this shows**

- **Recalibration helps only where it was fitted.** Haiku was too modest on familiar questions (78% confident, 91%
  right). Correcting that raised its confidence everywhere, including on questions it mostly gets wrong.
- **Two models agreeing is weak evidence on hard questions.** When Haiku and Sonnet agreed, they were right on 269
  of 277 familiar questions (97%), but only 91 of 173 harder ones (53%).
- **Combining signals ranked answers best but did not fix the threshold.** It separated right from wrong answers well
  on familiar questions (AUROC 0.96, against 0.82 for stated confidence) and less well on harder ones (0.78, against 0.65).
- **The stronger model alone was the better choice.** Sonnet made fewer errors on both sets than any version of Haiku.
- **With the correct option removed, both models still often answered.** Out of 150 questions, Haiku's stated
  confidence passed its threshold on 71 and Sonnet's on 110. Sonnet refused to pick a listed option on 34, Haiku on 2.

The 10% limit was also easy to meet on familiar questions, because Haiku was wrong on only 9% of them to begin
with. The threshold held back very few. A stricter limit would test it harder.

**What I would do in a real system:** calibrate on the questions it will actually receive, check calibration
separately for each type of question, and watch for unfamiliar questions before trusting any confidence score.

## Plan, written before any model was run

Claude Haiku 5.5 answers each multiple-choice question and gives a confidence from 0 to 100. Its first reply is
the answer being judged. These confidence scores are compared:

1. the confidence it states
2. the stated confidence, recalibrated on separate questions
3. how many of 5 repeated answers agree
4. whether a stronger model, Claude Sonnet 5.5, independently picks the same answer
5. 2, 3 and 4 combined

Sonnet answering alone, with its own stated confidence, is the baseline to beat.

| Set | Questions | Use |
|---|---|---|
| calibration | 300 from MedQA | fitting, and choosing the threshold for answering |
| test | 300 other MedQA questions | same kind of question as calibration |
| harder | 300 from MedXpertQA | specialist level, up to ten options |
| no answer | 150 test questions with the correct option removed | every answer is wrong, so confidence should fall |

The threshold is the lowest confidence that keeps errors under 10% with 95% certainty on the calibration set,
searching from strict to loose once at least 60 calibration questions would be answered (a
starting point picked on simulated data). Everything is fitted on calibration only. The other three sets are
scored once.

## What changed after the plan

- **Off-list answers.** With the correct option removed, models sometimes gave a letter that was not on the list. The
  code first asked again, which hid it. Before any scoring, I changed this to count as declining, and collected that
  set again. Replies already saved for the other sets were kept, so a few off-list answers there may have been retried.
- **Unfinished replies.** Sonnet ran out of room on 5 questions, after up to 16,000 tokens. They count as declining.
- **A bug in the first scoring.** The fitting code diverged for the last three Haiku rows, giving meaningless numbers. I
  fixed the solver, checked it against scikit-learn on the calibration set, and scored again. The other rows did not
  change, and nothing was tuned on the results.

## Run it

```bash
uv sync --extra llm
uv run pytest -q
```

The question files are not in this repo. To repeat the scoring from the recorded replies, with no API key:

```bash
mkdir -p data/raw
curl -L -o data/raw/medqa_test.jsonl https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/main/phrases_no_exclude_test.jsonl
curl -L -o data/raw/medxpertqa_text_test.jsonl https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA/resolve/main/Text/test.jsonl
uv run medcal score
uv run --extra chart python docs/chart.py
```

`uv run medcal run` collects new replies and needs Anthropic access. The saved replies cost $3.78. Failed attempts on
the 5 unfinished questions were not recorded and may have added up to about $2. The code now counts every attempt.

## Limits

- These are exam questions, not patient records, and no clinician reviewed them. This is not a clinical tool.
- Both question sets are public, so the models may have seen them in training. That would flatter the accuracy.
- The harder set differs in two ways at once: harder questions, and ten options instead of four.
- Each set has 150 to 300 questions, and one prompt was used throughout.

Questions: [MedQA](https://github.com/jind11/MedQA) (Jin et al., 2020) and [MedXpertQA](https://arxiv.org/abs/2501.18362) (Zuo et al., 2025).
