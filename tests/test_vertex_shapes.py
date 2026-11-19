"""Offline (plain Python, no ChimeraX) checks for vertex-shape selection.

    python tests/test_vertex_shapes.py

Builds synthetic star-shaped masks with a tip, a pit and an axial spike, then
checks determinism, exact point-group symmetry of the selection, one vertex per
orbit per unit, and that axis vertices only exist when a rotation axis does.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

import numpy as np
from scipy.spatial import cKDTree
import chimerax_auto_focus_masks as A


def make_mask(n, shape=(128, 128, 128), vox=2.0):
    c = (np.array(shape[::-1]) - 1) / 2 * vox
    k, j, i = np.meshgrid(*[np.arange(m) * vox for m in shape], indexing='ij')
    p = np.stack([i - c[0], j - c[1], k - c[2]], -1)
    r = np.linalg.norm(p, axis=-1)
    d = p / np.maximum(r[..., None], 1e-9)
    radius = np.full(r.shape, 70.)

    def bump(v, amp, width):
        v = np.asarray(v, float) / np.linalg.norm(v)
        for m in range(n):
            a = 2 * math.pi * m / n
            w = np.array([math.cos(a)*v[0]-math.sin(a)*v[1], math.sin(a)*v[0]+math.cos(a)*v[1], v[2]])
            radius[:] += amp * np.exp(-(np.arccos(np.clip(d @ w, -1, 1)) / width) ** 2)
    bump([1, .2, .5], 60, .22)
    bump([.2, 1, -.6], -35, .30)
    radius += 40 * np.exp(-(np.arccos(np.clip(d[..., 2], -1, 1)) / .2) ** 2)
    return (r <= radius).astype(np.float32), vox


def check(symmetry, n):
    vol, vox = make_mask(n)
    res = A.build_mesh(A.RayMask(vol, np.zeros(3), np.eye(3) * vox), symmetry=symmetry, panels=16)
    an = A.analyze_vertices(res, convex_angle=20., concave_angle=40.)      # explicit: independent of defaults
    again = A.analyze_vertices(res, convex_angle=20., concave_angle=40.)
    assert np.array_equal(an.kind, again.kind) and np.array_equal(an.units, again.units)
    rot = A.symmetry_matrices(symmetry)
    assert an.on_axis.sum() == (2 if n > 1 else 0), 'axis vertices'
    dirs = A.unit(res.vertices - res.center)
    tree = cKDTree(dirs)
    for r in rot:
        assert np.array_equal(an.kind[tree.query(dirs @ r.T)[1]], an.kind), 'selection not symmetric'
    flagged = set(an.orbit_ids[(an.kind != 0) & ~an.on_axis])
    for u in range(1, len(rot) + 1):
        sel = [v for v in A.select_vertex_shapes(an, 'unit', u, True) if not an.on_axis[v]]
        orbits = [an.orbit_ids[v] for v in sel]
        assert len(orbits) == len(set(orbits)) and set(orbits) == flagged, 'one per orbit per unit'
    pins = A.select_vertex_shapes(an, 'all', 1, True, pole_shapes=True)
    base = A.select_vertex_shapes(an, 'all', 1, True)
    assert set(pins) - set(base) == (set(np.flatnonzero(an.pinned)) - set(base) if n == 1 else set()), 'pole_shapes'
    if n == 1:
        assert len(set(pins) - set(base)) == 2
    print('%s ok: %d vertices, %d axis, %d convex, %d concave, %d panels replaced' % (
        symmetry, len(res.vertices), an.on_axis.sum(), (an.kind == 1).sum(),
        (an.kind == 2).sum(), an.suppressed_faces.sum()))


def check_focus_combination():
    """focus mask create builds soften(shape | original) as a local maximum."""
    from scipy.ndimage import gaussian_filter
    from chimerax_custom_utils.mask_utils import soften_binary, soften_binary_cropped
    rng = np.random.default_rng(5)
    orig = gaussian_filter(rng.random((70, 80, 90)), 3) > 0.55
    occ = np.zeros_like(orig)
    occ[15:40, 25:50, 30:60] = True
    for extend, width in ((0, 12), (0, 0), (3, 8), (2.5, 7.3)):
        full = soften_binary(occ | orig, width=width, extend=extend)
        so = soften_binary(orig, width=width, extend=extend)
        sl, local = soften_binary_cropped(occ, width=width, extend=extend)
        fast = so.copy()
        np.maximum(fast[sl], local, out=fast[sl])
        assert np.abs(full - fast).max() < 1e-6, 'combination (%s, %s)' % (extend, width)
    assert soften_binary_cropped(np.zeros((5, 5, 5), bool))[0] is None
    print('focus combination ok')


def check_angle_scales():
    """Relative thresholds are excess over the median; absolute=True acts on the dihedral itself."""
    vol, vox = make_mask(6)
    res = A.build_mesh(A.RayMask(vol, np.zeros(3), np.eye(3) * vox), symmetry='C6', panels=16)
    rel = A.analyze_vertices(res, convex_angle=3., concave_angle=30.)
    assert rel.reference > 10, 'a closed mostly-convex mesh has a clearly positive median dihedral'
    # concave excess is much larger in magnitude than convex excess: the scales are not comparable
    assert -rel.excess.min() > rel.excess.max()
    ab = A.analyze_vertices(res, convex_angle=rel.reference + 3., concave_angle=30. - rel.reference,
                            absolute=True)
    assert np.array_equal(rel.kind, ab.kind) and np.array_equal(rel.candidate, ab.candidate)
    # zero / negative thresholds are allowed (every local maximum is then a candidate)
    low = A.analyze_vertices(res, convex_angle=-5., concave_angle=30.)
    assert (low.kind == A.VERTEX_CONVEX).sum() >= (rel.kind == A.VERTEX_CONVEX).sum()
    try:
        A.analyze_vertices(res, convex_angle=float('nan'))
    except ValueError:
        pass
    else:
        raise AssertionError('non-finite threshold must be rejected')
    text = A.describe_vertex_analysis(res, rel, 0, 0)
    assert 'dihedral >=' in text and 'dihedral <=' in text
    print('angle scales ok (median dihedral %.1f deg, excess %.1f..%.1f)' %
          (rel.reference, rel.excess.min(), rel.excess.max()))


def check_local_maxima():
    """Default: every threshold-passing vertex is kept.  localMaxima true thins them."""
    vol, vox = make_mask(6)
    res = A.build_mesh(A.RayMask(vol, np.zeros(3), np.eye(3) * vox), symmetry='C6', panels=16)
    allv = A.analyze_vertices(res, convex_angle=-5., concave_angle=20.)
    assert np.array_equal(allv.kind, allv.candidate) and not allv.local_maxima
    thin = A.analyze_vertices(res, convex_angle=-5., concave_angle=20., local_maxima=True)
    assert thin.local_maxima and np.array_equal(thin.candidate, allv.candidate)
    assert np.all((thin.kind == allv.kind) | (thin.kind == A.VERTEX_PLAIN))
    assert (thin.kind != 0).sum() < (allv.kind != 0).sum(), 'thinning should drop something here'
    # no two directly connected survivors of the same type unless they are symmetry copies
    for v in np.flatnonzero(thin.kind):
        for u in thin.neighbours[v]:
            assert not (thin.kind[u] == thin.kind[v] and thin.orbit_ids[u] != thin.orbit_ids[v])
    text = A.describe_vertex_analysis(res, thin, 0, 0)
    assert 'localMaxima true' in text and 'localMaxima' not in A.describe_vertex_analysis(res, allv, 0, 0)
    print('local maxima opt-in ok (%d -> %d flagged)' % ((allv.kind != 0).sum(), (thin.kind != 0).sum()))


def check_shape_file_names():
    """Sub-model numbers in saved file names are zero-filled so they sort in model order."""
    import chimerax_focus_mask_create as F
    ids = [(15,)] + [(15, i) for i in range(1, 13)] + [(16,), (16, 1), (16, 2)] + [(17,), (17, 1, 3), (17, 1, 120), (17, 2, 4)]
    assert F._shape_suffix(ids, (15, 1)) == '_shape_15_01'
    assert F._shape_suffix(ids, (15, 12)) == '_shape_15_12'
    assert F._shape_suffix(ids, (16, 2)) == '_shape_16_2'                  # only 2 siblings: no padding
    assert F._shape_suffix(ids, (17, 1, 3)) == '_shape_17_1_003'          # per-level widths
    assert F._shape_suffix(ids, (17, 2, 4)) == '_shape_17_2_4'
    assert F._shape_suffix(ids, (3,)) == '_shape_3'                       # top level never padded
    names = [F._shape_suffix(ids, (15, i)) for i in range(1, 13)]
    assert names == sorted(names), 'names must sort in model order'
    assert F._shape_suffix((), (15, 7)) == '_shape_15_7'                  # no session info: unpadded
    print('shape file names ok')


def check_separation():
    vol, vox = make_mask(3)
    rm = A.RayMask(vol, np.zeros(3), np.eye(3) * vox)
    for sym in ('C1', 'C3'):
        res, area, _ = A.build_mesh_for_separation(rm, sym, 30.)
        ratio = A.mesh_spacing(res) / 30.
        assert 0.85 < ratio < 1.2, 'separation %s: spacing ratio %.2f' % (sym, ratio)
    print('separation ok')


if __name__ == '__main__':
    check_separation()
    check_angle_scales()
    check_local_maxima()
    check_focus_combination()
    check_shape_file_names()
    for sym, n in (('C1', 1), ('C3', 3), ('C6', 6)):
        check(sym, n)
