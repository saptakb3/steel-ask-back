"""Photo coach: names the likely camera problem and says how to retake the photo."""
import cv2
import numpy as np
import torch
from torch import nn

from .data import CAMERA_PROBLEMS, SEVERITY, degrade

STATES = ["ok"] + CAMERA_PROBLEMS
ADVICE = {
    "ok": "The photo looks fine.",
    "dark": "The photo looks too dark. Add light or use a longer exposure, then retake it.",
    "bright": "The photo looks too bright. Reduce the light or exposure, then retake it.",
    "blur": "The photo looks blurred. Hold the camera still, refocus, then retake it.",
    "noise": "The photo looks grainy. Add light and lower the ISO setting, then retake it.",
}


def photo_stats(image):
    """Simple measurements of light, sharpness and grain."""
    laplacian = cv2.Laplacian(image, cv2.CV_32F)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    grain = float(np.abs(cv2.filter2D(image, -1, kernel))[1:-1, 1:-1].mean())
    spread = float(image.std())
    smoothed = [cv2.GaussianBlur(image, (0, 0), s) for s in (0.7, 1.5, 3.0)]
    bands = [float((a - b).std()) for a, b in zip([image] + smoothed, smoothed)]
    low, median, high = np.percentile(image, [1, 50, 99])
    log = lambda v: float(np.log(v + 1e-4))
    return np.array([image.mean(), median, low, high, spread, float((image >= 0.998).mean()),
                     float((image <= 0.02).mean()), log(laplacian.std()), log(grain), log(spread),
                     *[log(b) for b in bands],
                     log(bands[0]) - log(bands[1]), log(bands[1]) - log(bands[2]),
                     log(grain) - log(spread)], dtype=np.float32)


class PhotoCoach:
    def __init__(self, mean, std, state):
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.net = self._build(len(self.mean))
        self.net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
        self.net.eval()

    @staticmethod
    def _build(size):
        return nn.Sequential(nn.Linear(size, 48), nn.ReLU(), nn.Dropout(0.1), nn.Linear(48, len(STATES)))

    @classmethod
    def train(cls, images, seed=0):
        """Learns from clean photos and simulated bad ones (severity 2 to 5)."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        rows, labels = [], []
        for image in images:
            for _ in range(2):  # clean photos count twice, to limit false alarms
                rows.append(photo_stats(image))
                labels.append(0)
            for label, problem in enumerate(CAMERA_PROBLEMS, start=1):
                rows.append(photo_stats(degrade(image, problem, int(rng.integers(2, len(SEVERITY[problem]) + 1)), rng)))
                labels.append(label)
        x, y = np.stack(rows), torch.tensor(labels)
        mean, std = x.mean(0), x.std(0) + 1e-6
        inputs = torch.from_numpy((x - mean) / std).float()
        net = cls._build(x.shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(60):
            for index in torch.randperm(len(y)).split(128):
                loss = nn.functional.cross_entropy(net(inputs[index]), y[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return cls(mean, std, net.state_dict())

    @torch.no_grad()
    def diagnose(self, image):
        """Returns (state, probability of that state)."""
        x = torch.from_numpy((photo_stats(image) - self.mean) / self.std).float()
        p = self.net(x).softmax(0)
        return STATES[int(p.argmax())], float(p.max())

    def arrays(self):
        return {"coach_mean": self.mean, "coach_std": self.std,
                **{f"coach_net.{k}": v.numpy() for k, v in self.net.state_dict().items()}}

    @classmethod
    def from_arrays(cls, arrays):
        prefix = "coach_net."
        return cls(arrays["coach_mean"], arrays["coach_std"],
                   {k[len(prefix):]: arrays[k] for k in arrays if k.startswith(prefix)})
