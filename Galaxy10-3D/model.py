"""Galaxy10 CNN and dihedral test-time augmentation."""
import numpy as np
import torch
from torch import nn


def cnn():
    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b),
                             nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 96),
                         nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(864, 10))


def load_model(path):
    model = cnn()
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return model.eval()


def transform(x, k):
    return torch.rot90(x.flip(-1) if k >= 4 else x, k % 4, (-2, -1))


@torch.inference_mode()
def predict(model, images, views=8):
    """NCHW float RGB in [0,1], on the same device as the network."""
    model.eval()
    return torch.stack([torch.cat([model(b).softmax(1) for b in transform(images, k).split(128)])
                        for k in range(views)]).mean(0).cpu().numpy()
