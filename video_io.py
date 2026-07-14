"""Video I/O helpers backed by PyAV.

Torchvision removed ``read_video`` and ``write_video`` in 0.24. This module
provides the small subset of their behavior used by the inference script.
"""

from fractions import Fraction

import av
import numpy as np
import torch


def read_video(path: str) -> torch.Tensor:
    """Read a video as a uint8 tensor with shape (frames, height, width, 3)."""
    with av.open(path) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]

    if not frames:
        raise ValueError(f"video contains no decodable frames: {path}")
    return torch.from_numpy(np.stack(frames))


def write_video(path: str, frames: torch.Tensor, fps: int) -> None:
    """Write an (frames, height, width, 3) uint8 tensor as H.264 video."""
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected video frames with shape (T, H, W, 3), got {tuple(frames.shape)}")

    frames = frames.detach().cpu().to(torch.uint8).numpy()
    height, width = frames.shape[1:3]
    with av.open(path, mode="w") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for array in frames:
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
