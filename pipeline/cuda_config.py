"""Configure CUDA devices before PyTorch is imported."""

from __future__ import annotations

import os


def set_cuda_device(device: str | None) -> str | None:
    """
    Pin GPU(s) via ``CUDA_VISIBLE_DEVICES`` (must run before ``import torch``).

    Examples: ``"0"``, ``"2"``, ``"0,1"``. ``None`` keeps the current environment.
    """
    if device is None:
        return os.environ.get("CUDA_VISIBLE_DEVICES")

    device = str(device).strip()
    if not device:
        return os.environ.get("CUDA_VISIBLE_DEVICES")

    os.environ["CUDA_VISIBLE_DEVICES"] = device
    if "," in device:
        os.environ["USE_MULTI_GPU"] = "1"
    else:
        os.environ["USE_MULTI_GPU"] = "0"
    return device


def apply_cuda_device_from_argv(argv: list[str] | None = None) -> str | None:
    """Parse ``--cuda-device ID`` from argv and apply it early."""
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cuda-device", default=None)
    args, _ = parser.parse_known_args(argv)
    return set_cuda_device(args.cuda_device)
