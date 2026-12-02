# Errata (found 3 Dec 2026, after submission)

We found these while building `reproduce_paper.py`, which recomputes the paper's numbers from
the committed caches. The submitted PDF (`final_submission/paper/paper.pdf`) is unchanged.

## 1. Judge-alone and gold-injection controls (paper Table III and its paragraph)

**Bug.** `pipeline/judge_controls.py --eval` stored the API results in a dictionary keyed by
question id only. Dream and LLaDA share question ids, and each model's prompt has its own
option list, so every Dream prompt that also had a LLaDA prompt was scored with LLaDA's
response. The fix keys by `(uid, model)`.

| Control | Submitted paper | Corrected | Chance / baseline |
|---|---|---|---|
| Judge-alone (GSM8K, n = 1,000) | 42.8% (428/1,000) | **57.3%** (573/1,000: 531/957 prompted + 42/43 single-answer items) | 45.0% uniform pick; listwise 78.0% |
| Gold injection (oracle-miss, n = 115) | 20.9% (24/115) | **27.0%** (31/115) | 12.9% |

Per model after the fix: judge-alone prompted items Dream 271/492, LLaDA 260/465 (LLaDA was
already correct); gold injection Dream 20, LLaDA 11.

**What changes in the text.**
- The paper says judge-alone is "below the 45.0% uniform pick". Corrected, it is 12.3 points
  above it. The decision model gets real signal from the candidate answers alone, which is
  consistent with prior knowledge of the answer (the contamination concern in Limitation 1).
- The paper says stripping reasoning drops accuracy by 35.2 points. Corrected, the drop is
  20.7 points (78.0% to 57.3%). The reasoning traces still matter, but less than stated.
- Gold injection becomes stronger evidence of answer knowledge: 27.0% against 12.9% chance.

No other number in Tables I to III uses this script. `reproduce_paper.py` checks the
corrected values.

## 2. Cached data: e-mail-like strings redacted

The diffusion models sometimes generated e-mail addresses inside candidate text (memorised
web text). Before committing the caches we replaced 538 such strings in 16 files with
`[email]`. Answers, features and decision-model results do not depend on them; every number
reproduces after the redaction.
