"""Replaces the estimated yes-rates with rates measured from people.

Collect answers in the app's Study tab first, then run:  python -m steelask.learn_questions
"""
import csv
import json
from collections import defaultdict

from .config import CLASSES, MODEL_DIR, ROOT
from .questions import QUESTIONS

ANSWERS_FILE = ROOT / "inspections" / "study_answers.csv"
PRIOR_WEIGHT = 4  # the starting estimate counts as this many answers


def learn(rows):
    """rows: dicts with defect, question and answer. "not sure" answers are skipped."""
    yes, total = defaultdict(int), defaultdict(int)
    for row in rows:
        if row["answer"] in ("yes", "no") and row["defect"] in CLASSES:
            key = row["question"], row["defect"]
            total[key] += 1
            yes[key] += row["answer"] == "yes"
    rates = {q.key: [round((yes[q.key, c] + PRIOR_WEIGHT * q.yes_rate[i]) / (total[q.key, c] + PRIOR_WEIGHT), 4)
                     for i, c in enumerate(CLASSES)] for q in QUESTIONS}
    return rates, sum(total.values())


def main():
    if not ANSWERS_FILE.exists():
        raise SystemExit("No study answers yet. Collect some in the app's Study tab first.")
    with ANSWERS_FILE.open(newline="", encoding="utf-8") as f:
        rates, count = learn(csv.DictReader(f))
    (MODEL_DIR / "question_rates.json").write_text(json.dumps({"answers_used": count, "yes_rates": rates}, indent=1))
    print(f"Learned question rates from {count} yes/no answers. Restart the app to use them.")


if __name__ == "__main__":
    main()
