"""Batch augmentation for pose sequences in the shoulder frame (applied on the GPU, before standardising).

Small rotation, scale, shear and shift of all (x, y) pairs, temporal speed jitter, and Gaussian noise.
There is deliberately no horizontal flip: handedness is already mirrored in the features, and a flip would
turn a word into a mirrored (different) sign.
"""
from __future__ import annotations

import torch


def temporal_jitter(x: torch.Tensor, strength: float) -> torch.Tensor:
    """Resample each clip along time with a random monotone speed profile (same length out)."""
    b, t, d = x.shape
    speed = 1 + strength * (torch.rand(b, t, device=x.device) * 2 - 1)
    pos = torch.cumsum(speed, dim=1)
    pos = (pos - pos[:, :1]) / (pos[:, -1:] - pos[:, :1]) * (t - 1)
    lo = pos.floor().long().clamp(0, t - 1)
    hi = (lo + 1).clamp(max=t - 1)
    w = (pos - lo)[..., None]
    gather = lambda i: torch.gather(x, 1, i[..., None].expand(-1, -1, d))
    return gather(lo) * (1 - w) + gather(hi) * w


def augment(x: torch.Tensor, rotate_deg: float = 10, scale: float = 0.1, shear: float = 0.1, shift: float = 0.1,
            jitter: float = 0.2, noise: float = 0.01) -> torch.Tensor:
    """x: (B, T, D) with D even, laid out as consecutive (x, y) pairs."""
    b, t, d = x.shape
    dev = x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * rotate_deg * torch.pi / 180
    sc = 1 + (torch.rand(b, device=dev) * 2 - 1) * scale
    sh = (torch.rand(b, device=dev) * 2 - 1) * shear
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    m = torch.stack([torch.stack([cos, -sin + sh], 1), torch.stack([sin, cos], 1)], 1)   # (B, 2, 2)
    xy = x.reshape(b, t, d // 2, 2) @ m.transpose(1, 2)[:, None]
    xy = xy + (torch.rand(b, 1, 1, 2, device=dev) * 2 - 1) * shift
    out = xy.reshape(b, t, d)
    if jitter:
        out = temporal_jitter(out, jitter)
    return out + noise * torch.randn_like(out)
