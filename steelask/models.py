"""The three classifiers. All share forward_features() and pooled()."""
import timm
import torch
from torch import nn

from .config import CLASSES, MODEL_DIR
from .data import to_batch

TIMM_NAMES = {"mobilenetv2": "mobilenetv2_100", "mobilenetv2_robust": "mobilenetv2_100",
              "efficientnet_b0": "efficientnet_b0"}


class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        layers, previous = [], 3
        for width in (16, 32, 64, 128):
            layers += [nn.Conv2d(previous, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            previous = width
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(previous, num_classes)

    def forward_features(self, x):
        return self.features(x)

    def pooled(self, maps):
        return maps.mean((2, 3))

    def forward(self, x):
        return self.classifier(self.dropout(self.pooled(self.forward_features(x))))


def build_model(name, num_classes=len(CLASSES)):
    if name == "small_cnn":
        return SmallCNN(num_classes)
    model = timm.create_model(TIMM_NAMES[name], pretrained=False, num_classes=num_classes, drop_rate=0.2)
    model.pooled = lambda maps: model.global_pool(maps)
    return model


def load_model(name):
    model = build_model(name)
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model, images, batch_size=32):
    """images: list of float arrays. Returns (logits, pooled features) as tensors."""
    logits, features = [], []
    for start in range(0, len(images), batch_size):
        pooled = model.pooled(model.forward_features(to_batch(images[start:start + batch_size])))
        features.append(pooled)
        logits.append(model.classifier(pooled))
    return torch.cat(logits), torch.cat(features)
