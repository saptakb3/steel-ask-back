"""Loading images, the leakage-safe split, and simulated camera problems."""
import random
import re

import cv2
import numpy as np
import torch

from .config import CLASSES, DATA_DIR, IMAGE_SIZE, SEED

# Consecutive NEU-DET images are often near-copies, so whole blocks of 30 images
# go to one part of the split instead of splitting image by image.
BLOCK_SIZE = 30
# patches_101 and patches_105 are the same file, so one is skipped
DUPLICATES = {"patches_105"}
BLOCKS = {"train": 5, "val": 1, "calibration": 2, "test": 2}

CAMERA_PROBLEMS = ["dark", "bright", "blur", "noise"]
SEVERITY = {
    "dark": [0.80, 0.65, 0.50, 0.38, 0.28],    # brightness multiplier
    "bright": [1.20, 1.45, 1.75, 2.10, 2.60],  # brightness multiplier
    "blur": [0.7, 1.2, 1.8, 2.5, 3.5],         # Gaussian sigma in pixels
    "noise": [5, 10, 20, 30, 45],              # Gaussian sigma on the 0-255 scale
}


def to_gray(array):
    """Any uint8 image array -> 200x200 float image in [0, 1]."""
    if array.ndim == 3:
        array = cv2.cvtColor(array[..., :3], cv2.COLOR_RGB2GRAY)
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
        array = cv2.resize(array, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return array.astype(np.float32) / 255


def load_image(path):
    array = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if array is None:
        raise ValueError(f"Could not read image: {path}")
    return to_gray(array)


def image_number(path):
    return int(re.search(r"(\d+)$", path.stem).group(1))


def make_split(root=DATA_DIR / "NEU-DET", seed=SEED):
    """Returns {part: [(path, class index), ...]}."""
    rng = random.Random(seed)
    split = {part: [] for part in BLOCKS}
    for label, name in enumerate(CLASSES):
        paths = sorted((root / name).glob("*.jpg"), key=image_number)
        if len(paths) != 300:
            raise FileNotFoundError(f"Expected 300 images in {root / name}, found {len(paths)}")
        blocks = [paths[i:i + BLOCK_SIZE] for i in range(0, 300, BLOCK_SIZE)]
        rng.shuffle(blocks)
        for part, count in BLOCKS.items():
            for block in blocks[:count]:
                split[part] += [(path, label) for path in block if path.stem not in DUPLICATES]
            blocks = blocks[count:]
    return split


def degrade(image, problem, severity, rng=None):
    """Simulates a bad photo. Severity 0 leaves the image unchanged; 5 is the worst."""
    if severity == 0 or problem == "clean":
        return image
    amount = SEVERITY[problem][severity - 1]
    if problem in ("dark", "bright"):
        result = image * amount
    elif problem == "blur":
        result = cv2.GaussianBlur(image, (0, 0), amount)
    elif problem == "noise":
        rng = rng or np.random.default_rng(0)
        result = image + rng.normal(0, amount / 255, image.shape)
    else:
        raise ValueError(f"Unknown camera problem: {problem}")
    # A real camera clips and rounds to 8 bits, so information is lost for good
    return (np.round(np.clip(result, 0, 1) * 255) / 255).astype(np.float32)


def field_mix(images, seed):
    """One random photo condition per image: a third clean, the rest degraded."""
    rng = np.random.default_rng(seed)
    mixed, conditions = [], []
    for image in images:
        if rng.random() < 1 / 3:
            problem, severity = "clean", 0
        else:
            problem, severity = str(rng.choice(CAMERA_PROBLEMS)), int(rng.integers(1, 6))
        mixed.append(degrade(image, problem, severity, rng))
        conditions.append((problem, severity))
    return mixed, conditions


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_batch(images):
    batch = torch.from_numpy(np.stack(images)).float().unsqueeze(1).repeat(1, 3, 1, 1)
    return (batch - MEAN) / STD
