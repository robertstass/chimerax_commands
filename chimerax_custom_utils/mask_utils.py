import numpy as np
from scipy.ndimage import distance_transform_edt
import math

def soften_binary(
    binary, width=12., extend=0.,
    voxel_lengths=(1., 1., 1.)
):
    """Apply extension/shrinkage and raised-cosine soft edge."""
    if width < 0 or not np.isfinite(width) or not np.isfinite(extend):
        raise ValueError("Invalid width or extend")

    binary = np.asarray(binary, dtype=bool)
    out = np.zeros(binary.shape, dtype=np.float32)

    if not binary.any():
        return out

    sizes = np.asarray(voxel_lengths, dtype=float)
    if np.any(sizes <= 0):
        raise ValueError("Voxel lengths must be positive")

    spacing = sizes / np.mean(sizes)
    margin = int(
        math.ceil((abs(extend) + width + 2) / min(spacing))
    ) + 2

    axes_nonzero = [
        np.flatnonzero(
            np.any(
                binary,
                axis=tuple(a for a in range(3) if a != i)
            )
        )
        for i in range(3)
    ]

    sl = tuple(
        slice(
            max(0, ids[0] - margin),
            min(binary.shape[i], ids[-1] + margin + 1)
        )
        for i, ids in enumerate(axes_nonzero)
    )

    hard = binary[sl]

    if extend > 0:
        hard = (
            distance_transform_edt(~hard, sampling=spacing)
            <= extend
        )
    elif extend < 0:
        hard = (
            distance_transform_edt(hard, sampling=spacing)
            > -extend
        )

    if not np.any(hard):
        return out

    if width == 0:
        local = hard.astype(np.float32)
    else:
        local = np.zeros(hard.shape, dtype=np.float32)
        local[hard] = 1.

        outside = distance_transform_edt(
            ~hard, sampling=spacing
        )
        rim = (~hard) & (outside < width)
        local[rim] = (
            0.5 + 0.5 * np.cos(np.pi * outside[rim] / width)
        ).astype(np.float32)

    out[sl] = local
    return out



