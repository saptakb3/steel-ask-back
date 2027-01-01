"""Measures everything on held-out images:  python -m steelask.evaluate

Writes results/metrics.json, which the app and the README use.
"""
import json
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from .calibrate import ALPHAS, UNKNOWN_FALSE_ALARMS
from .coach import STATES
from .config import CLASSES, DATA_DIR, MAIN_MODEL, MODEL_DIR, MODELS, RESULTS_DIR
from .data import CAMERA_PROBLEMS, degrade, field_mix, load_image, make_split, to_batch
from .engine import Inspector, grad_cam, make_shortlist, neighbour_distance
from .models import build_model, predict
from .questions import simulate_questions

LEAVE_ONE_OUT_MODEL = "mobilenetv2"
ALPHA = 0.05
XSDD_KNOWN = {"slag inclusion": "inclusion", "surface scratch": "scratches"}


def probabilities_for(inspector, images):
    logits, features = predict(inspector.model, images)
    return (logits / inspector.temperature).softmax(1).numpy().astype(float), features


def summarise_model(inspector, images, labels):
    probabilities, _ = probabilities_for(inspector, images)
    guess = probabilities.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, guess, average="macro", zero_division=0)
    per_class = precision_recall_fscore_support(labels, guess, labels=range(len(CLASSES)), zero_division=0)
    one = to_batch(images[:1])
    with torch.no_grad():
        for _ in range(5):
            inspector.model(one)
        start = time.perf_counter()
        for _ in range(40):
            inspector.model(one)
    return {"accuracy": float((guess == labels).mean()), "precision": precision, "recall": recall, "f1": f1,
            "confusion": confusion_matrix(labels, guess, labels=range(len(CLASSES))).tolist(),
            "per_class_f1": dict(zip(CLASSES, per_class[2].tolist())),
            "parameters": sum(p.numel() for p in inspector.model.parameters()),
            "size_mb": (MODEL_DIR / f"{inspector.model_name}.pt").stat().st_size / 1e6,
            "cpu_ms": (time.perf_counter() - start) / 40 * 1000}


def robustness(inspector, images, labels):
    table = {}
    for problem in CAMERA_PROBLEMS:
        table[problem] = []
        for severity in range(1, 6):
            rng = np.random.default_rng(100 + severity)
            p, _ = probabilities_for(inspector, [degrade(x, problem, severity, rng) for x in images])
            table[problem].append(float((p.argmax(1) == labels).mean()))
    return table


def shortlist_stats(probabilities, labels, threshold):
    lists = [make_shortlist(p, threshold) for p in probabilities]
    return {"coverage": float(np.mean([y in s for y, s in zip(labels, lists)])),
            "average_size": float(np.mean([len(s) for s in lists])),
            "single_answer_rate": float(np.mean([len(s) == 1 for s in lists]))}


def ask_back(inspector, mixes, labels, repeats=20):
    """mixes: predictions for five random sets of photo conditions."""
    result = {"asked_share": float(np.mean([len(make_shortlist(p, inspector.thresholds[ALPHA])) > 1
                                            for m in mixes for p in m])),
              "overall_before": float(np.mean([m.argmax(1) == labels for m in mixes])), "runs": []}
    for people in ("matching", "different"):
        for choose in ("best", "random"):
            for error_rate in (0.0, 0.1, 0.2, 0.3, 0.4):
                rng = np.random.default_rng(7)
                b, a, n = [], [], []
                for r in range(repeats):
                    before, after, count = simulate_questions(
                        inspector.questions, mixes[r % 5], labels, inspector.thresholds[ALPHA], error_rate, rng, choose, people)
                    b.append(before), a.append(after), n.append(count)
                b, a, n = map(np.concatenate, (b, a, n))
                share = result["asked_share"]
                result["runs"].append({
                    "people": people, "choose": choose, "error_rate": error_rate,
                    "before": float(b.mean()), "after": float(a.mean()), "questions": float(n.mean()),
                    "overall_after": result["overall_before"] + share * float(a.mean() - b.mean())})
    return result


def repeat_runs(images, labels):
    """Test accuracy of MobileNetV2 trained again with other random seeds (same split)."""
    result = {}
    for path in [MODEL_DIR / "mobilenetv2.pt", *sorted(MODEL_DIR.glob("seed_*.pt"))]:
        model = build_model("mobilenetv2")
        model.load_state_dict(torch.load(path, weights_only=True))
        guess = predict(model.eval(), images)[0].argmax(1).numpy()
        result[path.stem] = float((guess == labels).mean())
    return result


def flagged(inspector, features):
    return neighbour_distance(features, inspector.bank) / inspector.unknown_limit


def unknown_defects(inspector, images, field_images):
    """X-SDD has defect types the model never saw, but also a different camera."""
    root = DATA_DIR / "X-SDD"
    known = flagged(inspector, probabilities_for(inspector, images)[1])
    known_field = flagged(inspector, probabilities_for(inspector, field_images)[1])
    result = {"false_alarms_clean": float((known > 1).mean()), "false_alarms_field": float((known_field > 1).mean())}
    if not root.exists():
        return result
    result["xsdd"] = {}
    new = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        xs = [load_image(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in (".jpg", ".png", ".bmp")]
        p, features = probabilities_for(inspector, xs)
        score = flagged(inspector, features)
        row = {"images": len(xs), "flagged": float((score > 1).mean()), "same_type_as": XSDD_KNOWN.get(folder.name)}
        if row["same_type_as"]:
            row["accuracy"] = float((p.argmax(1) == CLASSES.index(row["same_type_as"])).mean())
        else:
            new.append(score)
        result["xsdd"][folder.name] = row
    new = np.concatenate(new)
    result["new_types_flagged"] = float((new > 1).mean())
    result["auroc_new_vs_clean"] = float(roc_auc_score(np.r_[np.zeros(len(known)), np.ones(len(new))], np.r_[known, new]))
    return result


def leave_one_out(images, labels, split):
    """Same camera, truly unseen defect: a model trained on five classes meets the sixth."""
    train_x = [load_image(p) for p, _ in split["train"]]
    cal_x = [load_image(p) for p, _ in split["calibration"]]
    train_y = np.array([y for _, y in split["train"]])
    cal_y = np.array([y for _, y in split["calibration"]])
    train_mix, cal_mix = field_mix(train_x, 1)[0], field_mix(cal_x, 3)[0]
    result = {}
    for index, name in enumerate(CLASSES):
        path = MODEL_DIR / "leave_one_out" / f"{name}.pt"
        if not path.exists():
            continue
        model = build_model(LEAVE_ONE_OUT_MODEL, len(CLASSES) - 1)
        model.load_state_dict(torch.load(path, weights_only=True))
        model.eval()
        pick = lambda xs, keep: [x for x, k in zip(xs, keep) if k]
        feats = lambda xs: predict(model, xs)[1]
        bank = torch.nn.functional.normalize(feats(pick(train_x, train_y != index) + pick(train_mix, train_y != index)), dim=1)
        limit = np.quantile(neighbour_distance(feats(pick(cal_mix, cal_y != index)), bank), 1 - UNKNOWN_FALSE_ALARMS)
        seen = neighbour_distance(feats(pick(images, labels != index)), bank)
        unseen = neighbour_distance(feats(pick(images, labels == index)), bank)
        result[name] = {"detected": float((unseen > limit).mean()), "false_alarms": float((seen > limit).mean()),
                        "auroc": float(roc_auc_score(np.r_[np.zeros(len(seen)), np.ones(len(unseen))], np.r_[seen, unseen]))}
    return result


def photo_coach(inspector, images):
    result = {"clean_called_ok": float(np.mean([inspector.coach.diagnose(x)[0] == "ok" for x in images])), "named_correctly": {}}
    for problem in CAMERA_PROBLEMS:
        rng = np.random.default_rng(55)
        result["named_correctly"][problem] = [
            float(np.mean([inspector.coach.diagnose(degrade(x, problem, s, rng))[0] == problem for x in images]))
            for s in range(1, 6)]
    return result


def pointing_game(inspector, images, items):
    """Does the hottest Grad-CAM point fall inside a marked defect box?"""
    path = DATA_DIR / "neu_boxes.json"
    if not path.exists():
        return None
    boxes = json.loads(path.read_text())
    hits, chance = {c: [] for c in CLASSES}, {c: [] for c in CLASSES}
    for image, (file, label) in zip(images, items):
        if file.stem not in boxes:
            continue
        size = image.shape[0]
        mask = np.zeros_like(image, dtype=bool)
        for cx, cy, w, h in boxes[file.stem]:
            x0, x1 = np.clip([(cx - w / 2) * size, (cx + w / 2) * size], 0, size).astype(int)
            y0, y1 = np.clip([(cy - h / 2) * size, (cy + h / 2) * size], 0, size).astype(int)
            mask[y0:y1, x0:x1] = True
        cam = grad_cam(inspector.model, image, label)
        hits[CLASSES[label]].append(bool(mask[np.unravel_index(cam.argmax(), cam.shape)]))
        chance[CLASSES[label]].append(float(mask.mean()))
    join = lambda d: float(np.mean([v for values in d.values() for v in values]))
    return {"images": sum(map(len, hits.values())), "hit_rate": join(hits), "random_point": join(chance),
            "per_class": {c: {"hit_rate": float(np.mean(hits[c])), "random_point": float(np.mean(chance[c]))} for c in CLASSES}}


def main():
    split = make_split()
    items = split["test"]
    images, labels = [load_image(p) for p, _ in items], np.array([y for _, y in items])
    field_images, conditions = field_mix(images, 1000)
    metrics = {"split": {k: len(v) for k, v in split.items()}, "alpha": ALPHA, "states": STATES, "models": {}}
    for name in MODELS:
        if not (MODEL_DIR / f"{name}_engine.npz").exists():
            continue
        print(f"Testing {name}...", flush=True)
        inspector = Inspector(name)
        clean, _ = probabilities_for(inspector, images)
        row = summarise_model(inspector, images, labels)
        row["robustness"] = robustness(inspector, images, labels)
        mixes = [probabilities_for(inspector, field_mix(images, 1000 + r)[0])[0] for r in range(5)]
        if name == MAIN_MODEL:
            main_mixes = mixes
        mixed = np.concatenate(mixes)
        row["field_accuracy"] = float((mixed.argmax(1) == np.tile(labels, 5)).mean())
        row["shortlists"] = {str(a): {"clean": shortlist_stats(clean, labels, inspector.thresholds[a]),
                                      "field": shortlist_stats(mixed, np.tile(labels, 5), inspector.thresholds[a])}
                             for a in ALPHAS}
        metrics["models"][name] = row
    inspector = Inspector(MAIN_MODEL)
    print("Testing the questions, unknown defects, photo coach and heatmaps...", flush=True)
    metrics["main_model"] = MAIN_MODEL
    metrics["answer_slip"] = inspector.questions.slip
    metrics["question_rates_measured"] = (MODEL_DIR / "question_rates.json").exists()
    metrics["ask_back"] = ask_back(inspector, main_mixes, labels)
    metrics["unknown"] = unknown_defects(inspector, images, field_images)
    metrics["leave_one_out"] = leave_one_out(images, labels, split)
    metrics["repeat_runs"] = repeat_runs(images, labels)
    metrics["photo_coach"] = photo_coach(inspector, images)
    metrics["pointing_game"] = pointing_game(inspector, images, items)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print("Saved results/metrics.json")


if __name__ == "__main__":
    main()
