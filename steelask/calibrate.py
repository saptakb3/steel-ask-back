"""Sets up the ask-back engine for each trained model:  python -m steelask.calibrate"""
import numpy as np
import torch

from .coach import PhotoCoach
from .config import MODEL_DIR, MODELS
from .data import field_mix, load_image, make_split
from .engine import fit_temperature, neighbour_distance
from .models import load_model, predict
from .questions import QuestionEngine, simulate_questions
from .shortlist import conformal_threshold

ALPHAS = [0.01, 0.05, 0.10, 0.20]
UNKNOWN_FALSE_ALARMS = 0.05


def choose_slip(probabilities, labels, threshold):
    """How much to distrust answers. Tuned on calibration images for people who differ from
    our assumptions and also slip 10% of the time."""
    scores = {}
    for slip in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        rng = np.random.default_rng(11)
        runs = [simulate_questions(QuestionEngine(slip=slip), probabilities, labels, threshold, 0.1, rng, people="different")[1]
                for _ in range(20)]
        scores[slip] = float(np.concatenate(runs).mean())
    return max(scores, key=scores.get), scores


def main():
    split = make_split()
    images = {part: [load_image(p) for p, _ in split[part]] for part in ("train", "val", "calibration")}
    labels = {part: torch.tensor([y for _, y in split[part]]) for part in images}

    print("Training the photo coach...")
    coach = PhotoCoach.train(images["train"])

    # Clean and bad photos together, because the app must cope with both
    mixed = {part: field_mix(images[part], seed)[0] for part, seed in (("train", 1), ("val", 2), ("calibration", 3))}
    for name in MODELS:
        if not (MODEL_DIR / f"{name}.pt").exists():
            print(f"Skipping {name}: not trained yet")
            continue
        model = load_model(name)
        val_logits, _ = predict(model, mixed["val"])
        temperature = fit_temperature(val_logits, labels["val"])

        logits, features = predict(model, mixed["calibration"])
        probabilities = (logits / temperature).softmax(1).numpy()
        thresholds = [conformal_threshold(probabilities, labels["calibration"].numpy(), a) for a in ALPHAS]

        slip, scores = choose_slip(probabilities, labels["calibration"].numpy(), thresholds[ALPHAS.index(0.05)])

        _, bank = predict(model, images["train"] + mixed["train"])
        bank = torch.nn.functional.normalize(bank, dim=1)
        limit = float(np.quantile(neighbour_distance(features, bank), 1 - UNKNOWN_FALSE_ALARMS))

        np.savez_compressed(MODEL_DIR / f"{name}_engine.npz", temperature=temperature, alphas=np.array(ALPHAS),
                            thresholds=np.array(thresholds), unknown_limit=limit, answer_slip=slip,
                            bank=bank.numpy().astype(np.float16), **coach.arrays())
        print(f"{name}: temperature={temperature:.2f} thresholds={np.round(thresholds, 3)} unknown_limit={limit:.3f} "
              f"answer_slip={slip} {({k: round(v, 3) for k, v in scores.items()})}")


if __name__ == "__main__":
    main()
