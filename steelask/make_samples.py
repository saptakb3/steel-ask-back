"""Copies a few held-out images into samples/ so the app works without the full datasets."""
import shutil

from .config import CLASSES, DATA_DIR, ROOT
from .data import make_split

UNSEEN = ["iron sheet ash", "finishing roll printing", "red iron", "oxide scale of plate system"]


def main(per_class=10, per_unseen=3):
    target = ROOT / "samples"
    shutil.rmtree(target, ignore_errors=True)
    test = make_split()["test"]
    for label, name in enumerate(CLASSES):
        paths = [p for p, y in test if y == label]
        folder = target / name
        folder.mkdir(parents=True)
        for path in paths[::len(paths) // per_class][:per_class]:
            shutil.copy(path, folder)
    for name in UNSEEN:
        paths = sorted((DATA_DIR / "X-SDD" / name).glob("*.jpg"))
        folder = target / f"unseen - {name}"
        folder.mkdir(parents=True)
        for path in paths[len(paths) // 6::len(paths) // per_unseen][:per_unseen]:
            shutil.copy(path, folder)


if __name__ == "__main__":
    main()
