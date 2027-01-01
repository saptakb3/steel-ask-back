"""Trains one classifier:  python -m steelask.train mobilenetv2"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch import nn

from .config import CLASSES, MODEL_DIR, MODELS, RESULTS_DIR, SEED
from .data import CAMERA_PROBLEMS, degrade, load_image, make_split, to_batch
from .models import TIMM_NAMES, build_model, predict


def augment(image, rng):
    """Flips plus mild lighting, blur and noise changes. Strong changes are kept for testing."""
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.5:
        image = image[::-1]
    image = (image - image.mean()) * rng.uniform(0.8, 1.2) + image.mean() * rng.uniform(0.75, 1.25)
    if rng.random() < 0.2:
        image = cv2.GaussianBlur(np.ascontiguousarray(image), (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        image = image + rng.normal(0, rng.uniform(0, 8) / 255, image.shape)
    return np.clip(image, 0, 1).astype(np.float32)


def augment_robust(image, rng):
    """Half the time, adds a camera problem at level 1 to 3. Levels 4 and 5 are never seen in training."""
    image = augment(image, rng)
    if rng.random() < 0.5:
        image = degrade(image, str(rng.choice(CAMERA_PROBLEMS)), int(rng.integers(1, 4)), rng)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--weights", help="ImageNet weights file (downloaded by timm if left out)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude", choices=CLASSES, help="leave one defect out (unknown-defect test)")
    parser.add_argument("--output", help="file name without extension")
    args = parser.parse_args()
    epochs = args.epochs or {"small_cnn": 25, "mobilenetv2_robust": 12}.get(args.model, 8)
    change = augment_robust if args.model.endswith("_robust") else augment

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    classes = [c for c in CLASSES if c != args.exclude]
    remap = {CLASSES.index(c): i for i, c in enumerate(classes)}
    split = make_split()
    parts = {}
    for part in ("train", "val"):
        items = [(load_image(p), remap[y]) for p, y in split[part] if y in remap]
        parts[part] = [x for x, _ in items], torch.tensor([y for _, y in items])

    model = build_model(args.model, len(classes))
    if args.model != "small_cnn":
        if args.weights:
            state = torch.load(args.weights, map_location="cpu", weights_only=True)
        else:
            import timm
            state = timm.create_model(TIMM_NAMES[args.model], pretrained=True).state_dict()
        state = {k: v for k, v in state.items() if not k.startswith("classifier")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert all(k.startswith("classifier") for k in missing) and not unexpected

    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    top_rate = 2e-3 if args.model == "small_cnn" else 4e-4
    optimizer = torch.optim.AdamW([{"params": body, "lr": top_rate}, {"params": head, "lr": max(top_rate, 2e-3)}],
                                  weight_decay=1e-2)
    images, labels = parts["train"]
    batch_size = 32
    steps = epochs * (len(images) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in optimizer.param_groups], total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best, best_state, log, start = (-1.0, -1e9), None, [], time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(images))[:steps // epochs * batch_size]
        for i in range(0, len(order), batch_size):
            index = order[i:i + batch_size]
            loss = loss_fn(model(to_batch([change(images[j], rng) for j in index])), labels[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        logits, _ = predict(model, parts["val"][0])
        accuracy = (logits.argmax(1) == parts["val"][1]).float().mean().item()
        val_loss = nn.functional.cross_entropy(logits, parts["val"][1]).item()
        log.append({"epoch": epoch + 1, "val_accuracy": accuracy, "val_loss": val_loss})
        print(f"{args.model} {epoch + 1}/{epochs} val_acc={accuracy:.4f} val_loss={val_loss:.4f} "
              f"t={time.time() - start:.0f}s", flush=True)
        if (accuracy, -val_loss) > best:
            best = (accuracy, -val_loss)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    name = args.output or args.model
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    torch.save(best_state, MODEL_DIR / f"{name}.pt")
    (RESULTS_DIR / f"train_{name.replace(chr(47), chr(95))}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
