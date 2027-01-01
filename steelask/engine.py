"""Combines the classifier, shortlist, unknown-defect check, photo coach and questions."""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .coach import ADVICE, PhotoCoach
from .config import CLASSES, IMAGE_SIZE, MAIN_MODEL, MODEL_DIR
from .data import to_batch
from .models import load_model, predict
from .questions import QuestionEngine
from .shortlist import make_shortlist

NEIGHBOURS = 5
QUESTION_FILE = MODEL_DIR / "question_rates.json"


def fit_temperature(logits, labels):
    """Softens over-confident probabilities (temperature scaling)."""
    grid = np.exp(np.linspace(np.log(0.3), np.log(6), 120))
    losses = [torch.nn.functional.cross_entropy(logits / t, labels).item() for t in grid]
    return float(grid[int(np.argmin(losses))])


def neighbour_distance(features, bank, k=NEIGHBOURS):
    """Mean distance to the k most similar training images. Large = unfamiliar."""
    features = torch.nn.functional.normalize(torch.as_tensor(features).float(), dim=1)
    return torch.cdist(features, bank).topk(k, largest=False).values.mean(1).numpy()


@dataclass
class Inspection:
    probabilities: np.ndarray
    shortlist: list
    familiarity: float          # distance divided by its limit; above 1 = unfamiliar
    photo_state: str
    photo_confidence: float
    advice: str
    answers: dict = field(default_factory=dict)

    @property
    def unknown(self):
        return self.familiarity > 1

    @property
    def top(self):
        return CLASSES[int(np.argmax(self.probabilities))]

    @property
    def decision(self):
        if self.unknown:
            return "refer"
        return "accept" if len(self.shortlist) == 1 else "ask"


class Inspector:
    def __init__(self, model_name=MAIN_MODEL):
        self.model_name = model_name
        self.model = load_model(model_name)
        with np.load(MODEL_DIR / f"{model_name}_engine.npz") as saved:
            arrays = {k: saved[k] for k in saved.files}
        self.temperature = float(arrays["temperature"])
        self.thresholds = dict(zip(arrays["alphas"].round(3).tolist(), arrays["thresholds"].tolist()))
        self.unknown_limit = float(arrays["unknown_limit"])
        self.bank = torch.from_numpy(arrays["bank"].astype(np.float32))
        self.coach = PhotoCoach.from_arrays(arrays)
        rates = json.loads(QUESTION_FILE.read_text())["yes_rates"] if QUESTION_FILE.exists() else None
        self.questions = QuestionEngine(rates, slip=float(arrays["answer_slip"]))

    def inspect(self, image, alpha=0.05):
        logits, features = predict(self.model, [image])
        probabilities = (logits / self.temperature).softmax(1)[0].numpy().astype(float)
        state, confidence = self.coach.diagnose(image)
        return Inspection(probabilities=probabilities,
                          shortlist=make_shortlist(probabilities, self.thresholds[alpha]),
                          familiarity=float(neighbour_distance(features, self.bank)[0] / self.unknown_limit),
                          photo_state=state, photo_confidence=confidence, advice=ADVICE[state])

    def answer(self, first, answers, alpha=0.05):
        """Applies the answers so far to the first inspection."""
        probabilities = self.questions.update(first.probabilities, answers)
        return Inspection(probabilities=probabilities,
                          shortlist=make_shortlist(probabilities, self.thresholds[alpha]),
                          familiarity=first.familiarity, photo_state=first.photo_state,
                          photo_confidence=first.photo_confidence, advice=first.advice, answers=dict(answers))

    def next_question(self, inspection):
        return self.questions.next_question(inspection.probabilities, inspection.shortlist, inspection.answers)

    def heatmap(self, image, class_index):
        """Grad-CAM: where the model looked for this class. Values in [0, 1]."""
        return grad_cam(self.model, image, class_index)


def grad_cam(model, image, class_index):
    with torch.enable_grad():
        maps = model.forward_features(to_batch([image])).detach().requires_grad_(True)
        score = model.classifier(model.pooled(maps))[0, class_index]
        gradient, = torch.autograd.grad(score, maps)
    cam = (gradient.mean((2, 3), keepdim=True) * maps).sum(1)[0].clamp(min=0).detach().numpy()
    cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    return cam / cam.max() if cam.max() > 0 else cam
