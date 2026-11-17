"""Offline (plain Python, no ChimeraX) checks for the low-pass filter, automask and the
standalone low-pass command line.      python tests/test_mask_tools.py
(The command-line check needs `pip install mrcfile`; it is skipped if mrcfile is missing.)"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repo root
sys.path.insert(0, ROOT)

import numpy as np
from chimerax_custom_utils.mask_utils import (
    low_pass_filter, low_pass_response, automask, soften_binary)


def wave(shape, axis, cycles, voxel=(1., 1., 1.)):
    idx = np.arange(shape[axis]) / shape[axis]
    wave1 = np.cos(2 * np.pi * cycles * idx)
    shp = [1, 1, 1]
    shp[axis] = shape[axis]
    return np.broadcast_to(wave1.reshape(shp), shape).astype(np.float32).copy()


def gain(filtered, original):
    return float(np.sum(filtered * original) / np.sum(original * original))


def check_low_pass():
    shape = (64, 64, 64)
    # 1 A voxels, cutoff 10 A: 3 cycles over 64 A (21 A) passes; 12 cycles (5.3 A) is stopped.
    for cycles, expect in ((3, 1.0), (12, 0.0)):
        w = wave(shape, 2, cycles)
        assert abs(gain(low_pass_filter(w, (1, 1, 1), 10.), w) - expect) < 1e-4, cycles
    # response is exactly 0.5 at the cutoff frequency (centred raised cosine)
    mid = low_pass_response(shape, (1., 1., 1.), 6.4, edge_width=4)[0, 0, 10]   # f = 10/64 = 1/6.4
    assert abs(mid - 0.5) < 1e-6
    # monotonic, within [0, 1], DC preserved
    r = low_pass_response(shape, (1., 1., 1.), 8., edge_width=3)[0, 0, :]
    assert r[0] == 1.0 and np.all(np.diff(r) <= 1e-12) and r.min() >= 0 and r.max() <= 1
    c = np.full(shape, 3.5, np.float32)
    assert np.allclose(low_pass_filter(c, (1, 1, 1), 10.), c, atol=1e-5)
    # anisotropic voxels: same number of cycles along z (2 A voxels) is half the frequency
    # per A, so 8 cycles over 128 A = 16 A passes a 10 A filter while along x it is stopped
    az = wave((64, 64, 64), 0, 8)
    assert gain(low_pass_filter(az, (2., 1., 1.), 10.), az) > 0.99
    ax = wave((64, 64, 64), 2, 12)
    assert gain(low_pass_filter(ax, (2., 1., 1.), 10.), ax) < 1e-4
    # gaussian: 0.5 at the cutoff
    g = low_pass_response(shape, (1., 1., 1.), 6.4, kind='gaussian')[0, 0, 10]
    assert abs(g - 0.5) < 1e-6
    for bad in (0, -5, 1.5):                                    # beyond Nyquist / invalid
        try:
            low_pass_filter(c, (1, 1, 1), bad)
        except ValueError:
            continue
        raise AssertionError('expected ValueError for resolution %s' % bad)
    print('low pass ok')


def relion_reference(img, threshold, extend, width):
    """Brute-force transcription of autoMask() in RELION's src/jaz/... mask.cpp (cubic voxels)."""
    msk = (img >= threshold).astype(float)
    shape = msk.shape

    def shifted(a, d, fill):
        out = np.full(shape, fill, dtype=a.dtype)
        src = tuple(slice(max(0, -x), shape[i] - max(0, x)) for i, x in enumerate(d))
        dst = tuple(slice(max(0, x), shape[i] - max(0, -x)) for i, x in enumerate(d))
        out[dst] = a[src]            # out[p + d] = a[p]  i.e. neighbour at p - d
        return out

    def offsets(limit2, size):
        r = range(-size, size + 1)
        return [(a, b, c, a*a + b*b + c*c) for a in r for b in r for c in r if a*a + b*b + c*c < limit2]

    if extend > 0:
        cp, out = msk.copy(), msk.copy()
        for a, b, c, r2 in offsets(extend * extend, int(np.ceil(extend))):
            out[(shifted(cp, (a, b, c), 0.) > 0.999) & (cp < 0.001)] = 1.
        msk = out
    elif extend < 0:
        cp, out = msk.copy(), msk.copy()
        for a, b, c, r2 in offsets(extend * extend, int(abs(np.ceil(extend)))):
            out[(shifted(cp, (a, b, c), 1.) < 0.001) & (cp > 0.999)] = 0.
        msk = out
    if width > 0:
        cp, out = msk.copy(), msk.copy()
        best = np.full(shape, 9999.)
        for a, b, c, r2 in offsets(width * width + 1e-9, int(np.ceil(width))):
            hit = (shifted(cp, (a, b, c), 0.) > 0.999) & (cp < 0.001)
            best[hit] = np.minimum(best[hit], r2)
        near = best < width * width
        out[near] = 0.5 + 0.5 * np.cos(np.pi * np.sqrt(best[near]) / width)
        msk = out
    return msk


def check_against_relion():
    """soften_binary(strict=True) must reproduce RELION's autoMask (mask.cpp) exactly."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(11)
    img = gaussian_filter(rng.random((30, 30, 30)), 2.5)
    img = (img - img.min()) / (img.max() - img.min())
    thr = 0.55
    results = {}
    for extend, width in ((0, 5), (2, 4), (3, 6), (2.5, 4.5), (-2, 4), (-3, 0), (4, 0)):
        ref = relion_reference(img, thr, extend, width)
        strict = soften_binary(img >= thr, width=width, extend=extend, strict=True)
        loose = soften_binary(img >= thr, width=width, extend=extend)
        assert np.abs(ref - strict).max() < 1e-5, (extend, width, np.abs(ref - strict).max())
        results[(extend, width)] = int(np.sum(np.abs(ref - loose) > 1e-5))
    assert results[(0, 5)] == 0 and results[(2.5, 4.5)] == 0       # conventions only differ at exact ties
    assert results[(3, 6)] > 0 and results[(-2, 4)] > 0            # ... which integer extends hit
    print('matches RELION autoMask; voxels differing with strict=False: %s' % results)


def relion_low_pass_response(n, angpix, low_pass, filter_edge_width=2):
    """Transcription of lowPassFilterMap() in RELION's fftw.cpp for a cubic n^3 map, laid out
    like numpy's rfftn."""
    ires_filter = int(np.floor((n * angpix) / low_pass + 0.5))
    half = int(filter_edge_width / 2)
    edge_low = max(0., (ires_filter - half) / float(n))
    edge_high = min(n // 2 + 1, (ires_filter + half) / float(n))
    edge_width = edge_high - edge_low
    k = np.fft.fftfreq(n, d=1.0 / n)
    j = np.fft.rfftfreq(n, d=1.0 / n)
    res = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + j[None, None, :] ** 2) / n
    out = np.ones(res.shape)
    out[res > edge_high] = 0.
    mid = (res >= edge_low) & (res <= edge_high)
    out[mid] = 0.5 + 0.5 * np.cos(np.pi * (res[mid] - edge_low) / edge_width)
    return out


def check_low_pass_against_relion():
    for n, angpix, res, edge in ((32, 1.5, 15., 2), (32, 1.5, 10., 6), (48, 1.1, 20., 2), (40, 2.0, 9., 4)):
        mine = low_pass_response((n, n, n), (angpix,) * 3, res, edge_width=edge, kind='relion')
        ref = relion_low_pass_response(n, angpix, res, edge)
        assert np.abs(mine - ref).max() < 1e-12, (n, angpix, res, edge, np.abs(mine - ref).max())
    rng = np.random.default_rng(4)
    data = rng.standard_normal((32, 32, 32)).astype(np.float32)
    ref = np.fft.irfftn(np.fft.rfftn(data) * relion_low_pass_response(32, 1.5, 15., 2), s=data.shape, axes=(0, 1, 2))
    assert np.abs(low_pass_filter(data, (1.5,) * 3, 15., 2, kind='relion') - ref).max() < 1e-5
    # the exact-cutoff cosine filter differs from RELION's only by the shell rounding
    exact = low_pass_response((32, 32, 32), (1.5,) * 3, 15., 2, kind='cosine')
    assert np.abs(exact - relion_low_pass_response(32, 1.5, 15., 2)).max() > 0.01
    print('matches RELION lowPassFilterMap (fftw.cpp)')


def blob_map(n=64, noise=0.05, seed=2):
    k, j, i = np.mgrid[:n, :n, :n].astype(float)
    c = (n - 1) / 2
    body = np.exp(-(((i - c) / 9) ** 2 + ((j - c) / 9) ** 2 + ((k - c) / 14) ** 2))
    island = 0.5 * np.exp(-(((i - 8) / 2) ** 2 + ((j - 8) / 2) ** 2 + ((k - 8) / 2) ** 2))
    rng = np.random.default_rng(seed)
    return (body + island + noise * rng.standard_normal((n, n, n))).astype(np.float32)


def check_automask():
    data = blob_map()
    vox = (1., 1., 1.)
    mask, info = automask(data, vox, resolution=6., relative_threshold=0.3, extend=2, width=6)
    assert mask.dtype == np.float32 and mask.min() >= 0 and mask.max() <= 1
    assert mask[32, 32, 32] == 1.0 and mask[0, 63, 63] == 0.0
    again, _ = automask(data, vox, resolution=6., relative_threshold=0.3, extend=2, width=6)
    assert np.array_equal(mask, again), 'automask not deterministic'
    # absolute threshold equal to the one the relative threshold resolved to
    abs_mask, _ = automask(data, vox, resolution=6., threshold=info['threshold'], extend=2, width=6)
    assert np.array_equal(mask, abs_mask)
    # same recipe by hand: lowpass, threshold, soften
    by_hand = soften_binary(low_pass_filter(data, vox, 6., kind='relion') >= info['threshold'], width=6, extend=2,
                            strict=True)
    assert np.array_equal(mask, by_hand)
    # Angstrom units are pixels x voxel size
    m_px, _ = automask(data, (2., 2., 2.), resolution=12., relative_threshold=0.3, extend=2, width=3)
    m_a, i_a = automask(data, (2., 2., 2.), resolution=12., relative_threshold=0.3, extend=4, width=6,
                        units='angstroms')
    assert np.allclose(m_px, m_a, atol=1e-6) and abs(i_a['extend_px'] - 2) < 1e-9
    # island removal
    m_all, i_all = automask(data, vox, resolution=4., relative_threshold=0.15, extend=0, width=0)
    m_big, i_big = automask(data, vox, resolution=4., relative_threshold=0.15, extend=0, width=0,
                            keep_largest=True)
    assert i_all['components'] >= 2 and i_big['voxels'] < i_all['voxels'] and m_big[8, 8, 8] == 0
    # invert and errors
    inv, _ = automask(data, vox, resolution=6., relative_threshold=0.3, extend=2, width=6, invert=True)
    assert np.allclose(inv, 1 - mask)
    try:
        automask(data, vox, resolution=6., threshold=1e6)
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError for unreachable threshold')
    print('automask ok')


def check_union_with_soft_input():
    """keepSoft / level logic: re-binarizing a soft edge at 0.5 dilates it by ~width/2."""
    n, w = 120, 12
    x = np.arange(n)
    soft = np.where(x <= 40, 1.0, np.where(x >= 40 + w, 0.0, 0.5 + 0.5 * np.cos(np.pi * (x - 40) / w)))
    soft = soft[:, None, None] * np.ones((1, 3, 3))

    def half_point(profile):
        p = profile[:, 1, 1]
        return float(np.interp(0.5, p[::-1], x[::-1]))
    base = half_point(soft)
    shifts = {lv: half_point(soften_binary(soft >= lv, width=w)) - base for lv in (0.5, 0.9, 0.95)}
    assert abs(shifts[0.5] - w / 2) < 1.0, shifts
    assert shifts[0.95] < shifts[0.9] < shifts[0.5] and shifts[0.95] < 2.5, shifts
    print('soft input ok (half-point shift in voxels: %s)' % {k: round(v, 2) for k, v in shifts.items()})


def check_command_line():
    try:
        import mrcfile
    except ImportError:
        print('command line check skipped (mrcfile not installed)')
        return
    data = blob_map()
    with tempfile.TemporaryDirectory() as tmp:
        src, out = os.path.join(tmp, 'in.mrc'), os.path.join(tmp, 'out.mrc')
        with mrcfile.new(src) as m:
            m.set_data(data)
            m.voxel_size = 1.5
            m.header.origin = (10., 20., 30.)
        for attempt in range(2):                    # second run must overwrite, not fail
            done = subprocess.run([sys.executable, os.path.join(ROOT, 'chimerax_low_pass.py'),
                                   src, out, '--resolution', '9'], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
        with mrcfile.open(out) as m:
            got, vs, org = np.array(m.data), float(m.voxel_size.x), float(m.header.origin.z)
        expect = low_pass_filter(data, (1.5, 1.5, 1.5), 9.)
        assert np.allclose(got, expect, atol=1e-5) and abs(vs - 1.5) < 1e-6 and org == 30.
        bad = subprocess.run([sys.executable, os.path.join(ROOT, 'chimerax_low_pass.py'),
                              src, out, '--resolution', '2'], capture_output=True, text=True)
        assert bad.returncode != 0 and 'Nyquist' in bad.stderr, 'beyond-Nyquist must fail loudly'
    print('command line ok')


if __name__ == '__main__':
    check_low_pass()
    check_automask()
    check_union_with_soft_input()
    check_against_relion()
    check_low_pass_against_relion()
    check_command_line()
