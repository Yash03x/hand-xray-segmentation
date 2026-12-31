"""Small U-shaped model. The weight archive stores numeric arrays only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [8, 16, 32, 64, 96]
        self.enc = nn.ModuleList(block(a, b) for a, b in zip([1] + widths, widths))
        self.up = nn.ModuleList(
            nn.Conv2d(a, b, 1) for a, b in zip(widths[:0:-1], widths[-2::-1])
        )
        self.dec = nn.ModuleList(block(2 * w, w) for w in widths[-2::-1])
        self.out = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        stack = []
        for i, encode in enumerate(self.enc):
            if i:
                x = F.max_pool2d(x, 2)
            x = encode(x)
            stack.append(x)
        for proj, decode, skip in zip(self.up, self.dec, stack[-2::-1]):
            x = F.interpolate(proj(x), size=skip.shape[-2:], mode="nearest")
            x = decode(torch.cat((x, skip), dim=1))
        return self.out(x)


def loss(logits, y, valid):
    p = logits.sigmoid() * valid
    y = y * valid
    axes = (1, 2, 3)
    dice = (2 * (p * y).sum(axes) + 1) / (p.sum(axes) + y.sum(axes) + 1)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return 1 - dice.mean() + ((bce * valid).sum(axes) / valid.sum(axes)).mean()


def save(net, path):
    np.savez_compressed(
        path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    )


def restore(path):
    net = UNet()
    with np.load(path, allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in data})
    return net.eval()


@torch.inference_mode()
def predict(net, images, device="cpu", batch=8):
    tensor = torch.from_numpy(images).float().unsqueeze(1) / 255
    net.eval()
    return np.concatenate(
        [
            net(x.to(device)).sigmoid().squeeze(1).cpu().numpy()
            for x in tensor.split(batch)
        ]
    )
