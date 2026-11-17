import numpy as np
from scipy.ndimage import distance_transform_edt
import math

def soften_binary(
    binary, width=12., extend=0.,
    voxel_lengths=(1., 1., 1.), strict=False
):
    """Apply extension/shrinkage and raised-cosine soft edge (full-size array).
    strict=True reproduces RELION's relion_mask_create exactly: see soften_binary_cropped."""
    binary = np.asarray(binary, dtype=bool)
    sl, local = soften_binary_cropped(binary, width, extend, voxel_lengths, strict)
    out = np.zeros(binary.shape, dtype=np.float32)
    if sl is not None:
        out[sl] = local
    return out


def soften_binary_cropped(
    binary, width=12., extend=0.,
    voxel_lengths=(1., 1., 1.), strict=False
):
    """As soften_binary, but returns (slices, local_array): the softened mask
    is zero everywhere outside the crop box 'slices'.  (None, None) if empty.
    Lets callers combine masks without touching the whole grid.

    Extension adds background voxels within distance `extend` of the mask and shrinking
    removes mask voxels within `extend` of the background.  The two conventions differ only
    for voxels at exactly that distance (integer extends on a cubic grid): strict=False
    (default, the long-standing behaviour here) includes them, strict=True (RELION,
    `r2 < extend^2`) excludes them.  The soft edge is identical in both."""
    if width < 0 or not np.isfinite(width) or not np.isfinite(extend):
        raise ValueError("Invalid width or extend")

    binary = np.asarray(binary, dtype=bool)

    if not binary.any():
        return None, None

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
        dist = distance_transform_edt(~hard, sampling=spacing)
        hard = (dist < extend) if strict else (dist <= extend)
    elif extend < 0:
        dist = distance_transform_edt(hard, sampling=spacing)
        hard = (dist >= -extend) if strict else (dist > -extend)

    if not np.any(hard):
        return None, None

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

    return sl, local





# ---------------------------------------------------------------------------
# Voxel geometry helper
# ---------------------------------------------------------------------------

def grid_voxel_lengths_kji(grid):
    """Actual lengths (A) of the three grid-index basis vectors, in k,j,i order,
    matching the array order of grid.matrix()."""
    origin = np.asarray(grid.ijk_to_xyz((0, 0, 0)), dtype=float)
    lengths_ijk = [
        np.linalg.norm(np.asarray(grid.ijk_to_xyz(tuple(int(a == b) for a in range(3))),
                                  dtype=float) - origin)
        for b in range(3)
    ]
    return tuple(reversed(lengths_ijk))


def soft_input_note(values, level):
    """Warning text if `values` look like a soft mask (bounded 0..1, with partial values)
    that is about to be binarized below 0.9, else None.  Binarizing a soft edge at 0.5 and
    re-softening dilates it by roughly half the width of its own edge."""
    values = np.asarray(values)
    if level >= 0.9 or values.size == 0:
        return None
    lo, hi = float(values.min()), float(values.max())
    if lo < -1e-6 or hi > 1.0 + 1e-6:
        return None                       # a density map, not a 0..1 mask
    nonzero = int(np.count_nonzero(values > 0))
    if nonzero == 0:
        return None
    partial = int(np.count_nonzero((values > 0) & (values < level)))
    if partial / nonzero <= 0.01:
        return None
    return ('This looks like a soft mask (%.0f%% of its non-zero voxels are below level %.2g); '
            'binarizing there dilates it by roughly half the width of its own edge. Use level '
            '0.9-0.95 to limit that.' % (100.0 * partial / nonzero, level))


def check_orthogonal_grid(grid, tol=1e-3):
    """Raise ValueError unless the grid axes are at 90 degrees (the Fourier filter
    and the distance transforms assume an orthogonal grid)."""
    angles = getattr(grid, 'cell_angles', (90., 90., 90.))
    if any(abs(float(a) - 90.0) > tol for a in angles):
        raise ValueError('map grid is not orthogonal (cell angles %s); resample it onto an '
                         'orthogonal grid first' % (tuple(angles),))


# ---------------------------------------------------------------------------
# Low-pass filter
# ---------------------------------------------------------------------------

def _low_pass_setup(shape, voxel_lengths, resolution, edge_width, kind):
    """Validate and return (fz, fy, fx, shape_fn): 1D frequency axes in cycles/A (shaped for
    broadcasting over the rfftn grid) and the function mapping a radial frequency array to
    the filter response."""
    shape = tuple(int(s) for s in shape)
    lengths = [float(v) for v in voxel_lengths]
    if resolution <= 0 or not np.isfinite(resolution):
        raise ValueError('resolution must be a positive number of Angstroms')
    if edge_width < 0 or not np.isfinite(edge_width):
        raise ValueError('edge width must be >= 0 (Fourier pixels)')
    nyquist = min(1.0 / (2.0 * v) for v in lengths)
    cutoff = 1.0 / resolution
    if cutoff >= nyquist:
        raise ValueError('resolution %.3g A is at or beyond Nyquist (%.3g A) so the filter '
                         'would do nothing' % (resolution, 1.0 / nyquist))
    if kind not in ('cosine', 'relion', 'gaussian'):
        raise ValueError("kind must be 'cosine', 'relion' or 'gaussian'")
    fz = np.fft.fftfreq(shape[0], d=lengths[0])
    fy = np.fft.fftfreq(shape[1], d=lengths[1])[:, None]
    fx = np.fft.rfftfreq(shape[2], d=lengths[2])[None, :]
    step = 1.0 / max(s * v for s, v in zip(shape, lengths))      # one Fourier pixel

    if kind == 'gaussian':
        def shape_fn(f):
            return np.exp(-math.log(2.0) * (f / cutoff) ** 2)
    elif kind == 'relion':
        shell = int(math.floor(cutoff / step + 0.5))             # ROUND(box * angpix / resolution)
        half_shells = int(edge_width) // 2
        low, high = max(shell - half_shells, 0) * step, (shell + half_shells) * step

        def shape_fn(f):
            if high <= low:
                return (f <= shell * step).astype(np.float64)
            response = np.where(f < low, 1.0, 0.0)
            ramp = (f >= low) & (f <= high)
            response[ramp] = 0.5 + 0.5 * np.cos(math.pi * (f[ramp] - low) / (high - low))
            return response
    else:
        half = 0.5 * edge_width * step
        low, high = max(cutoff - half, 0.0), cutoff + half

        def shape_fn(f):
            if high <= low:                                       # brick wall
                return (f <= cutoff).astype(np.float64)
            response = np.where(f <= low, 1.0, 0.0)
            ramp = (f > low) & (f < high)
            response[ramp] = 0.5 + 0.5 * np.cos(math.pi * (f[ramp] - low) / (high - low))
            return response
    return fz, fy, fx, shape_fn


def low_pass_response(shape, voxel_lengths, resolution, edge_width=2.0, kind='cosine'):
    """Radial low-pass transfer function on the rfftn grid of an array.

    shape          array shape (k, j, i)
    voxel_lengths  voxel size in A along (k, j, i)
    resolution     cutoff in A; the filter is 0.5 at spatial frequency 1/resolution
    edge_width     'cosine'/'relion': full width of the raised-cosine edge, in Fourier
                   pixels (1 Fourier pixel = 1/(longest box side in A)); 0 = brick wall
    kind           'cosine' (default): 1 below the edge, 0 above it, raised cosine in
                   between, centred exactly on the cutoff; 'relion': the same shape but
                   quantized as in RELION's lowPassFilterMap (fftw.cpp): the cutoff is
                   rounded to a whole Fourier shell, round(box side / resolution), and the
                   edge half width is int(edge_width / 2) shells (edge_width 2 -> +-1
                   shell); identical to RELION for cubic maps; 'gaussian':
                   exp(-ln2 (f/fc)^2)
    """
    fz, fy, fx, shape_fn = _low_pass_setup(shape, voxel_lengths, resolution, edge_width, kind)
    f = np.sqrt(fz[:, None, None] ** 2 + fy[None] ** 2 + fx[None] ** 2)
    return shape_fn(f)


def low_pass_filter(data, voxel_lengths, resolution, edge_width=2.0, kind='cosine'):
    """Fourier low-pass filter of a 3D array (k, j, i) with voxel sizes in A.

    Periodic boundaries are assumed (as in RELION): density touching the box
    edge will leak to the opposite side.  Returns float32, same shape.  Single-precision,
    multithreaded FFT; the filter response is built one z-slab at a time, so memory
    stays near two copies of the map.
    """
    import scipy.fft as sfft
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError('expected a 3D array')
    fz, fy, fx, shape_fn = _low_pass_setup(data.shape, voxel_lengths, resolution, edge_width, kind)
    ft = sfft.rfftn(data, workers=-1)                       # complex64
    fy2, fx2 = fy ** 2, fx ** 2
    for k in range(data.shape[0]):
        f = np.sqrt(fz[k] ** 2 + fy2 + fx2)
        ft[k] *= shape_fn(f).astype(np.float32)
    return sfft.irfftn(ft, s=data.shape, workers=-1, overwrite_x=True).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Automask: low-pass -> threshold -> (clean up) -> extend -> raised-cosine edge.
# This is the recipe of relion_mask_create and of cryoSPARC's Volume Tools /
# dynamic masking.
# ---------------------------------------------------------------------------

def automask(data, voxel_lengths, resolution=15., threshold=None, relative_threshold=0.2,
             extend=3., width=12., units='pixels', edge_width=2.0, keep_largest=False,
             fill_holes=False, invert=False):
    """Make a soft mask from a density map.  Returns (mask, info dict).

    resolution          low-pass cutoff in A applied before thresholding (0 = none), using
                        the RELION-quantized cosine filter (kind='relion')
    threshold           absolute level on the low-passed map; if None, use
                        relative_threshold x max of the low-passed map (cryoSPARC style)
    extend, width       dilation and raised-cosine width, in 'pixels' (mean voxel size;
                        RELION's and cryoSPARC Volume Tools' units) or 'angstroms'
                        (cryoSPARC refinement near / far-near)
    keep_largest        keep only the largest connected component (face connectivity)
    fill_holes          fill internal cavities of the binary mask
    """
    from scipy import ndimage
    if units not in ('pixels', 'angstroms'):
        raise ValueError("units must be 'pixels' or 'angstroms'")
    data = np.asarray(data, dtype=np.float32)
    lengths = tuple(float(v) for v in voxel_lengths)
    if resolution:
        filtered = low_pass_filter(data, lengths, resolution, edge_width, kind='relion')
    else:
        filtered = data
    top = float(filtered.max())
    if threshold is None:
        if not 0 < relative_threshold <= 1:
            raise ValueError('relative threshold must be in (0, 1]')
        if top <= 0:
            raise ValueError('map has no positive density to threshold')
        threshold = relative_threshold * top
    binary = filtered >= threshold
    if not binary.any():
        raise ValueError('no voxels reach the threshold %.4g (maximum is %.4g)' % (threshold, top))
    if fill_holes:
        binary = ndimage.binary_fill_holes(binary)
    labels, n_components = ndimage.label(binary)       # always counted, for the report
    if keep_largest and n_components > 1:
        sizes = np.bincount(labels.ravel())[1:]
        binary = labels == (1 + int(np.argmax(sizes)))
    mean_voxel = float(np.mean(lengths))
    scale = 1.0 if units == 'pixels' else 1.0 / mean_voxel
    mask = soften_binary(binary, width=width * scale, extend=extend * scale, voxel_lengths=lengths,
                         strict=True)      # RELION's `<` convention
    if invert:
        mask = (1.0 - mask).astype(np.float32)
    info = dict(threshold=float(threshold), filtered_max=top, voxels=int(binary.sum()),
                components=int(n_components), mean_voxel=mean_voxel,
                extend_px=extend * scale, width_px=width * scale)
    return mask, info
