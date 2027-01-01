"""The ask-back step: choose the most useful question and update the prediction."""
from dataclasses import dataclass

import numpy as np

from .config import CLASSES
from .shortlist import make_shortlist


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    hint: str
    yes_rate: tuple  # chance of a "yes" for each class, in the order of CLASSES


# Starting estimates, set by looking at sample images. They are NOT measured from
# people. Collect answers in the app's study mode, then run
#   python -m steelask.learn_questions
# to replace them with measured rates.
#                       crazing inclusion patches pitted rolled scratches
QUESTIONS = [
    Question("bright_lines", "Do you see bright lines or streaks?",
             "Lighter than the metal around them, usually long and straight.",
             (0.03, 0.05, 0.05, 0.05, 0.05, 0.95)),
    Question("cracks", "Do you see fine, branching cracks?",
             "Thin dark lines that split and join, like dried mud.",
             (0.92, 0.03, 0.08, 0.05, 0.15, 0.03)),
    Question("blotches", "Are there large dark blotches?",
             "Wide dark areas with uneven edges.",
             (0.05, 0.20, 0.95, 0.15, 0.08, 0.05)),
    Question("dots", "Are there many small dots or pits?",
             "Lots of small, roundish spots.",
             (0.15, 0.05, 0.15, 0.95, 0.35, 0.03)),
    Question("spread", "Does the defect cover most of the image?",
             "Answer no if it sits in only one or two places.",
             (0.95, 0.08, 0.50, 0.90, 0.85, 0.10)),
    Question("smooth", "Is the metal around the defect smooth and plain?",
             "Answer no if the background is rough or grainy.",
             (0.05, 0.95, 0.05, 0.30, 0.05, 0.85)),
    Question("flecks", "Do you see many short dark flecks or dashes?",
             "Small slanted marks scattered over a rough surface.",
             (0.12, 0.30, 0.05, 0.15, 0.90, 0.05)),
]
ANSWERS = ("yes", "no", "not sure")


def entropy(p):
    p = np.clip(p, 1e-12, 1)
    return float(-(p * np.log2(p)).sum())


class QuestionEngine:
    def __init__(self, yes_rates=None, slip=0.0):
        """slip: how often the system expects a person to answer wrongly by mistake."""
        self.slip = slip
        self.questions = {q.key: q for q in QUESTIONS}
        self.yes_rates = {q.key: np.array(q.yes_rate, dtype=float) for q in QUESTIONS}
        if yes_rates:
            for key, rates in yes_rates.items():
                if key in self.yes_rates:
                    self.yes_rates[key] = np.array(rates, dtype=float)

    def expected_yes(self, key):
        return self.yes_rates[key] * (1 - 2 * self.slip) + self.slip

    def update(self, probabilities, answers):
        """Bayes' rule. answers = {question key: "yes" | "no" | "not sure"}."""
        result = np.array(probabilities, dtype=float)
        for key, answer in answers.items():
            if answer not in ANSWERS:
                raise ValueError(f"Unknown answer: {answer}")
            if answer != "not sure":
                yes = self.expected_yes(key)
                result = result * (yes if answer == "yes" else 1 - yes)
        return result / result.sum()

    def information_gain(self, probabilities, key):
        """How much doubt, in bits, this question is expected to remove."""
        yes = self.expected_yes(key)
        chance_yes = float((probabilities * yes).sum())
        after = 0.0
        for chance, likelihood in ((chance_yes, yes), (1 - chance_yes, 1 - yes)):
            if chance > 0:
                after += chance * entropy(probabilities * likelihood / chance)
        return entropy(probabilities) - after

    def next_question(self, probabilities, shortlist, asked=()):
        """The question that best separates the shortlisted defects, or None."""
        remaining = [k for k in self.questions if k not in asked]
        if len(shortlist) < 2 or not remaining:
            return None
        focus = np.zeros(len(CLASSES))
        focus[list(shortlist)] = np.asarray(probabilities)[list(shortlist)]
        focus /= focus.sum()
        return self.questions[max(remaining, key=lambda k: self.information_gain(focus, k))]


def simulate_questions(engine, probabilities, labels, threshold, error_rate, rng, choose="best", people="matching",
                       max_questions=3):
    """Plays the ask-back step with simulated people, for every photo with more than one possible defect.

    people="matching": answers follow the same yes-rates the system assumes (optimistic).
    people="different": each answer comes from someone whose yes-rates differ from the system's.
    error_rate: extra chance that an answer is flipped by mistake.
    Returns (right before, right after, questions asked), one entry per photo.
    """
    before, after, asked = [], [], []
    for p, y in zip(probabilities, labels):
        shortlist = make_shortlist(p, threshold)
        if len(shortlist) == 1:
            continue
        answers, current = {}, p
        while len(shortlist) > 1 and len(answers) < max_questions:
            if choose == "best":
                key = engine.next_question(current, shortlist, answers).key
            else:
                key = str(rng.choice([k for k in engine.questions if k not in answers]))
            rate = engine.yes_rates[key][y]
            if people == "different":
                rate = 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) * 0.6 + rng.normal(0, 1))))
            yes = rng.random() < rate
            if rng.random() < error_rate:
                yes = not yes
            answers[key] = "yes" if yes else "no"
            current = engine.update(p, answers)
            shortlist = make_shortlist(current, threshold)
        before.append(p.argmax() == y)
        after.append(current.argmax() == y)
        asked.append(len(answers))
    return np.array(before), np.array(after), np.array(asked)
