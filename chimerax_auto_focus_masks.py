#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2026)

"""Symmetry-preserving, area-regularized cryo-EM mask mesh for ChimeraX.

Open this file from a .cxc startup script. Requires ChimeraX, NumPy, SciPy.

    auto focus mesh mask #2 symmetry C3 panels 16 colorByArea true

The combined command creates a reviewable mesh and editable shapes; no voxel masks are created.
All panel coordinates, outward normals and areas are in scene Angstrom coordinates.
"""

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree


_EPS = 1.0e-10


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _EPS)

def _normalize_vectors(v):
    return unit(v)

def rotation_z(degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def symmetry_matrices(symbol):
    """Point-group rotations, with RELION orientation conventions.

    Cyclic and dihedral matrices are constructed directly. Higher-order
    groups use ChimeraX's own orientation-aware group matrices in ChimeraX.
    SciPy's canonical groups provide a non-ChimeraX testing fallback only.
    """
    s = symbol.strip().upper()
    match = re.fullmatch(r'([CD])([1-9][0-9]*)', s)
    if match:
        family, order = match.group(1), int(match.group(2))
        if order > 120:
            raise ValueError('Symmetry order above 120 is not supported')
        rotations = [rotation_z(k * 360.0 / order) for k in range(order)]
        if family == 'D':
            flip = np.diag([1.0, -1.0, -1.0])
            rotations += [flip @ r for r in rotations]
        return np.asarray(rotations)
    if s not in ('T', 'O', 'I', 'I1', 'I2', 'I3', 'I4'):
        raise ValueError('Expected Cn, Dn, T, O, I, I1, I2, I3 or I4, got %r' % symbol)
    ico_orientations = {'I': '222', 'I1': '222', 'I2': '222r',
                        'I3': 'n25', 'I4': 'n25r'}
    try:
        from chimerax.geometry.symmetry import (tetrahedral_symmetry_matrices,
                octahedral_symmetry_matrices)
        from chimerax.geometry.icosahedron import icosahedral_symmetry_matrices
    except ImportError:
        # Offline synthetic tests: group algebra, NOT RELION's orientation.
        from scipy.spatial.transform import Rotation
        group = 'I' if s.startswith('I') else s
        return Rotation.create_group(group).as_matrix()
    if s == 'T':
        places = tetrahedral_symmetry_matrices(orientation='z3')
    elif s == 'O':
        places = octahedral_symmetry_matrices()
    else:
        places = icosahedral_symmetry_matrices(orientation=ico_orientations[s])
    return np.array([np.asarray(p.matrix)[:, :3] for p in places], dtype=float)


class RayMask:
    """Trilinear samples in scene coordinates from an ndarray in k,j,i order."""

    def __init__(self, values, origin, basis, level=0.5, sample_step=None):
        self.values = np.asarray(values)
        if self.values.ndim != 3:
            raise ValueError('Mask must be a 3D array')
        self.origin = np.asarray(origin, dtype=float)
        self.basis = np.asarray(basis, dtype=float)
        self.inverse = np.linalg.inv(self.basis)
        self.level = float(level)
        self.shape = np.asarray(self.values.shape[::-1], dtype=int)
        self.center = self.origin + self.basis @ ((self.shape - 1) * 0.5)
        corners = np.array(np.meshgrid(*[(0, n-1) for n in self.shape], indexing='ij')).reshape(3, -1).T
        xyz_corners = self.origin + corners @ self.basis.T
        self.max_radius = float(np.max(np.linalg.norm(xyz_corners - self.center, axis=1))) + 1.0
        voxel_lengths = np.linalg.norm(self.basis, axis=0)
        self.sample_step = float(sample_step if sample_step is not None else min(voxel_lengths) * 0.8)
        if self.sample_step <= 0:
            raise ValueError('sampleStep must be positive')
        if self.max_radius / self.sample_step > 5000:
            raise ValueError('Too many radial samples. Increase sampleStep')
        n_full = int(math.ceil(self.max_radius / self.sample_step))
        delta = self.max_radius / n_full
        # Same sample positions as sampling out to the far corner of the map, but
        # stopping at the extent of the mask, so results are unchanged.
        n_used = min(n_full, int(math.ceil(self._mask_extent(voxel_lengths) / delta)))
        self.r_samples = delta * np.arange(n_used + 1)
        self.max_radius = float(self.r_samples[-1])
        self.center_value = float(self.sample_values(self.center[None, :])[0])

    def _mask_extent(self, voxel_lengths):
        """Radius beyond which no ray can find mask (bounding box corners + margin).
        Rays are only sampled out to here instead of to the far corner of the
        map, which is much shorter for an object sitting in a large box."""
        inside = self.values >= self.level
        lo, hi = [], []
        for axis in range(3):
            other = tuple(a for a in range(3) if a != axis)
            hit = np.flatnonzero(inside.any(axis=other))
            if len(hit) == 0:
                return float('inf')          # no mask: keep the old error path
            lo.append(hit[0])
            hi.append(hit[-1])
        # array axes are k,j,i; basis columns are i,j,k
        lo, hi = lo[::-1], hi[::-1]
        corners = np.array([[(lo, hi)[(c >> a) & 1][a] for a in range(3)] for c in range(8)], float)
        xyz = self.origin + corners @ self.basis.T
        # +3 voxels: trilinear crossings lie up to one voxel outside the last voxel
        # above the level, and the sampling grid needs a closing step.
        return float(np.max(np.linalg.norm(xyz - self.center, axis=1))) + 3.0 * float(np.max(voxel_lengths)) + 2.0 * self.sample_step

    @classmethod
    def from_volume(cls, volume, level=0.5, sample_step=None):
        grid = volume.data
        p0 = np.asarray(grid.ijk_to_xyz((0, 0, 0)), dtype=float)
        grid_basis = np.column_stack([
            np.asarray(grid.ijk_to_xyz(tuple(int(a == b) for a in range(3))), dtype=float) - p0
            for b in range(3)
        ])
        place = np.asarray(volume.scene_position.matrix, dtype=float)
        scene_origin = place[:, :3] @ p0 + place[:, 3]
        scene_basis = place[:, :3] @ grid_basis
        return cls(grid.matrix(), scene_origin, scene_basis, level, sample_step)

    def sample_values(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        ijk = (xyz - self.origin) @ self.inverse.T
        return map_coordinates(self.values, [ijk[:, 2], ijk[:, 1], ijk[:, 0]],
                               order=1, mode='constant', cval=0.0, prefilter=False)

    def radii(self, directions):
        """Outermost level crossing along each ray (ignores internal cavities)."""
        directions = unit(directions)
        out = np.empty(len(directions), dtype=float)
        r = self.r_samples
        # Chunk to limit temporary allocations on large point groups.
        for start in range(0, len(directions), 96):
            d = directions[start:start+96]
            pts = self.center[None, None, :] + d[:, None, :] * r[None, :, None]
            v = self.sample_values(pts.reshape(-1, 3)).reshape(len(d), len(r))
            inside = v >= self.level
            present = np.any(inside, axis=1)
            if not np.all(present):
                raise ValueError('%d of %d rays missed the mask at level %.4g. '
                                 'Try another centre/threshold or check star-shapedness.' %
                                 (np.count_nonzero(~present), len(d), self.level))
            last = len(r) - 1 - np.argmax(inside[:, ::-1], axis=1)
            if np.any(last >= len(r) - 1):
                raise ValueError('Mask touches volume boundary on a ray. '
                                 'Use a mask with margin around the object.')
            rows = np.arange(len(d))
            lo, hi = v[rows, last], v[rows, last + 1]
            fraction = np.clip((lo - self.level) / np.maximum(lo - hi, _EPS), 0.0, 1.0)
            out[start:start+len(d)] = r[last] + fraction * (r[last+1] - r[last])
        return out


@dataclass
class MeshResult:
    vertices: np.ndarray
    faces: np.ndarray
    areas: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    unit_ids: np.ndarray
    symmetry: str
    area_cv_before: float
    area_cv_after: float
    initial_vertices: np.ndarray
    optimizer_success: bool
    optimizer_message: str
    center: np.ndarray = None       # symmetry centre (scene coordinates)
    rotations: np.ndarray = None    # (G,3,3) point-group rotations about centre


def _unique_orbit(point, rotations, tol=1e-7):
    points = np.einsum('gij,j->gi', rotations, point)
    out = []
    for p in points:
        if not any(np.linalg.norm(p - q) < tol for q in out):
            out.append(p)
    return unit(np.asarray(out))


def _fixed_points(symmetry, rotations):
    s = symmetry.upper()
    if s[0] in 'CD':
        return np.array([[0., 0., 1.], [0., 0., -1.]])
    if s == 'T':
        # ChimeraX RELION T has a 3-fold axis along +Z.
        # For SciPy fallback, derive a 3-fold axis from group matrices.
        z = np.array([0., 0., 1.])
        # RELION's T has a 3-fold z-axis, while SciPy's offline
        # reference frame has tetrahedral 3-fold axes along body diagonals.
        if sum(np.linalg.norm(r @ z - z) < 1.e-5 for r in rotations) >= 3:
            base = z
        else:
            candidates = [r for r in rotations if abs(np.trace(r)) < 1e-5]
            eigval, eigvec = np.linalg.eig(candidates[0])
            base = unit(eigvec[:, np.argmin(abs(eigval - 1))].real)
        return _unique_orbit(base, rotations)
    if s == 'O':
        # Axis of a 4-fold rotation, always six vertices.
        candidates = [r for r in rotations if abs(np.trace(r) - 1.) < 1e-5]
        eigval, eigvec = np.linalg.eig(candidates[0])
        base = unit(eigvec[:, np.argmin(abs(eigval - 1))].real)
        return _unique_orbit(base, rotations)
    # Icosahedral 5-fold axes, 12 vertices.  Eigenvectors of 72-degree rotations.
    candidates = [r for r in rotations if abs(np.trace(r) - (1 + 2*math.cos(2*math.pi/5))) < 1e-4]
    eigval, eigvec = np.linalg.eig(candidates[0])
    base = unit(eigvec[:, np.argmin(abs(eigval - 1))].real)
    return _unique_orbit(base, rotations)


def _seed_directions(rotations, fixed, count, phase):
    """Deterministic farthest-point group-orbit sampling on the sphere."""
    # Fixed set of quasi-uniform candidate directions, shifted by phase.
    n_candidates = max(250, 30 * count)
    idx = np.arange(n_candidates, dtype=float) + 0.5
    z = 1.0 - 2.0 * idx / n_candidates
    angle = idx * (math.pi * (3.0 - math.sqrt(5.0))) + math.radians(phase)
    candidates = np.column_stack((np.sqrt(1.0 - z*z)*np.cos(angle),
                                  np.sqrt(1.0-z*z)*np.sin(angle), z))
    chosen = []
    all_points = np.asarray(fixed)
    # Orbits of all candidates at once: (candidates, |G|, 3).
    cand_orbits = np.einsum('gij,cj->cgi', rotations, candidates)
    for k in range(count):
        tree = cKDTree(all_points)
        # A candidate's entire orbit must be sufficiently far from existing vertices.
        # Deterministic: np.argmax takes the lowest candidate index among ties.
        dist = tree.query(cand_orbits.reshape(-1, 3), k=1)[0].reshape(len(candidates), -1)
        best = int(np.argmax(dist.min(axis=1)))
        chosen.append(candidates[best])
        all_points = np.vstack((all_points, cand_orbits[best]))
        # Avoid exact reuse, though a fixed candidate reused after placing its orbit
        # would score ~0, so this is mainly a determinism precaution.
    return unit(np.array(chosen))

def _build_orbits(fixed, seeds, rotations):
    parts = [np.asarray(fixed)]
    orbit_indices = []
    # Fixed points form a union of one or more symmetry orbits.  Group them by
    # acting on each point, and keep original vertex indices.
    accounted = set()
    for i in range(len(fixed)):
        if i in accounted:
            continue
        transformed = np.einsum('gij,j->gi', rotations, fixed[i])
        matching = [j for j, f in enumerate(fixed)
                    if np.min(np.linalg.norm(transformed-f, axis=1)) < 1e-6]
        orbit_indices.append(np.array(matching, dtype=int))
        accounted.update(matching)
    for seed in seeds:
        orbit = np.einsum('gij,j->gi', rotations, seed)
        start = sum(len(p) for p in parts)
        parts.append(orbit)
        orbit_indices.append(np.arange(start, start+len(orbit), dtype=int))
    return unit(np.concatenate(parts, axis=0)), orbit_indices


def _triangulate(directions):
    f = np.asarray(ConvexHull(directions).simplices, dtype=np.int32)
    va, vb, vc = directions[f[:, 0]], directions[f[:, 1]], directions[f[:, 2]]
    normals = np.cross(vb-va, vc-va)
    flip = np.einsum('ij,ij->i', normals, va+vb+vc) < 0
    f[flip, 1], f[flip, 2] = f[flip, 2].copy(), f[flip, 1].copy()
    return f


def _mesh_geometry(vertices, faces):
    a, b, c = vertices[faces[:,0]], vertices[faces[:,1]], vertices[faces[:,2]]
    cross = np.cross(b-a, c-a)
    mag = np.linalg.norm(cross, axis=1)
    area = 0.5*mag
    normal = cross / np.maximum(mag[:,None], _EPS)
    center = (a+b+c)/3.0
    e2 = (np.sum((a-b)**2, axis=1) + np.sum((b-c)**2, axis=1)
          + np.sum((c-a)**2, axis=1))
    quality = 4 * math.sqrt(3) * area / np.maximum(e2, _EPS)
    return area, center, normal, quality


def _cv(a):
    return float(np.std(a)/np.mean(a))


def _check_topology(dirs, faces, rotations, tol=2e-5):
    tree = cKDTree(dirs)
    triangle_set = {tuple(sorted(map(int, f))) for f in faces}
    for r in rotations:
        err, mapping = tree.query(dirs @ r.T)
        if np.max(err) > tol or len(set(mapping.tolist())) != len(dirs):
            return False
        if any(tuple(sorted(mapping[f].tolist())) not in triangle_set for f in faces):
            return False
    return True


def _unit_assignments(vertices, faces, symmetry, rotations, center=None):
    s = symmetry.upper()
    origin = np.zeros(3) if center is None else np.asarray(center, dtype=float)
    mid = unit(vertices[faces].mean(axis=1) - origin)
    n = int(s[1:]) if s[0] in 'CD' else 0
    if n:
        a = (np.arctan2(mid[:,1], mid[:,0]) + 2*math.pi) % (2*math.pi)
        sectors = np.floor((a + 1.e-8) * n / (2*math.pi)).astype(int) % n
        if s.startswith('D'):
            sectors += n * (mid[:,2] < 0)
        return sectors
    # For polyhedral groups, transform each face-centre orbit onto the index
    # of the first matching group operator. Axis-stabilised faces may not have
    # a unique asymmetric-unit assignment; documented in README.
    tree = cKDTree(mid)
    units = np.full(len(faces), -1, dtype=int)
    for i in range(len(faces)):
        if units[i] != -1:
            continue
        for j, r in enumerate(rotations):
            d, hit = tree.query(r @ mid[i])
            if d < 1.e-5 and units[hit] == -1:
                units[hit] = j
    units[units < 0] = 0
    return units


# ---------------------------------------------------------------------------
# Mesh coarseness in real units.
#
# For (nearly) equilateral panels with neighbouring panel CENTRES a distance s
# apart, the edge length is sqrt(3)*s and the panel area (3*sqrt(3)/4)*s^2.
# So   total panels = surface area / (1.299 * s^2),   independent of symmetry,
# pixel size and mask complexity.  Shapes sit on panel centres, so s is the
# approximate centre-to-centre spacing of the shapes.
# ---------------------------------------------------------------------------

AREA_PER_SPACING2 = 3.0 * math.sqrt(3.0) / 4.0


def estimate_surface_area(ray_mask, samples=6000):
    """Area (A^2) of the radial surface the mesh will lie on.

    Uses the same outermost-crossing radii as the mesh (so internal cavities
    are ignored consistently), triangulated on a fine Fibonacci sphere.  It
    slightly underestimates rough surfaces, which is the right bias: only
    features the mesh can follow should count.
    """
    idx = np.arange(samples, dtype=float) + 0.5
    z = 1.0 - 2.0 * idx / samples
    a = idx * (math.pi * (3.0 - math.sqrt(5.0)))
    dirs = np.column_stack((np.sqrt(1.0 - z*z) * np.cos(a), np.sqrt(1.0 - z*z) * np.sin(a), z))
    pts = ray_mask.center + dirs * ray_mask.radii(dirs)[:, None]
    tri = ConvexHull(dirs).simplices
    a_, b_, c_ = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    return float(0.5 * np.sum(np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1)))


def achievable_panel_counts(symmetry, rotations, limit=2000):
    """Total triangle counts the symmetric mesher can produce: 2V-4 with
    V = fixed vertices + |G| per seed.  Coarse steps for large groups."""
    nfix = len(_fixed_points(symmetry.upper(), rotations))
    out, k = [], 1
    while True:
        f = 2 * (nfix + len(rotations) * k) - 4
        if f > limit:
            return out
        out.append(f)
        k += 1


def panels_for_separation(ray_mask, symmetry, separation, rotations=None):
    """(panels per symmetry unit, estimated area) for a centre spacing in A."""
    if separation <= 0:
        raise ValueError('separation must be positive (Angstroms)')
    rotations = symmetry_matrices(symmetry.upper()) if rotations is None else rotations
    area = estimate_surface_area(ray_mask)
    return area / (AREA_PER_SPACING2 * separation ** 2 * len(rotations)), area


def build_mesh_for_separation(ray_mask, symmetry, separation, max_passes=3, **kwargs):
    """Mesh whose neighbouring panel centres are ~'separation' A apart.

    The area-based estimate (panels = area / (1.299 s^2)) is only a first guess:
    a coarse polyhedron inscribed in the surface has less area than the smooth
    surface, so the real spacing is wider than the formula says.  The true
    spacing is therefore measured on built meshes and the panel count rescaled
    (spacing ~ panels^-1/2).  These calibration builds skip the (expensive)
    area regularization, which changes the spacing very little; the mesh size
    that comes out closest to the request is then built once with full
    regularization.  Returns (result, area, passes).
    """
    rotations = symmetry_matrices(symmetry.upper())
    panels, area = panels_for_separation(ray_mask, symmetry, separation, rotations)
    nfix = len(_fixed_points(symmetry.upper(), rotations))

    def mesh_size(p):
        nseed = max(1, round((p * len(rotations) + 4 - 2 * nfix) / (2 * len(rotations))))
        return 2 * (nfix + len(rotations) * nseed) - 4

    cheap = dict(kwargs, regularize_iterations=0)
    best_panels, best_err, tried = None, None, set()
    for npass in range(1, max_passes + 1):
        try:
            result = build_mesh(ray_mask, symmetry=symmetry, panels=panels,
                                rotations=rotations, **cheap)
        except ValueError:
            if best_panels is None:
                raise
            break       # a refinement failed; keep the best size so far
        spacing = mesh_spacing(result)
        err = abs(math.log(spacing / separation))
        if best_panels is None or err < best_err:
            best_panels, best_err = panels, err
        tried.add(mesh_size(panels))
        if err < 0.08:
            break
        panels = panels * (spacing / separation) ** 2
        if panels > 500 or mesh_size(panels) in tried:
            break
    result = build_mesh(ray_mask, symmetry=symmetry, panels=best_panels,
                        rotations=rotations, **kwargs)
    return result, area, npass


def mesh_spacing(result):
    """Median distance between centres of edge-adjacent panels (A)."""
    owner = {}
    pairs = []
    for fi, f in enumerate(result.faces):
        for c in range(3):
            a, b = int(f[c]), int(f[(c + 1) % 3])
            key = (min(a, b), max(a, b))
            if key in owner:
                pairs.append((owner[key], fi))
            else:
                owner[key] = fi
    d = [np.linalg.norm(result.centers[i] - result.centers[j]) for i, j in pairs]
    return float(np.median(d))


def build_mesh(ray_mask, symmetry='C1', panels=16, phase=0.0,
               regularize_iterations=30, shape_weight=0.12,
               symmetrize='mean', rotations=None):
    """Return a full, exactly point-group-symmetric triangular mesh.

    'panels' is a target per symmetry copy: achievable counts are discrete.
    Optimization changes vertex directions, not faces, for stable panel IDs.
    """
    symmetry = symmetry.upper()
    rotations = symmetry_matrices(symmetry) if rotations is None else np.asarray(rotations)
    if panels <= 0 or panels * len(rotations) < 4 or panels > 500:
        raise ValueError('panels must be at least 4 in total and at most 500 per symmetry unit')
    if regularize_iterations < 0 or regularize_iterations > 300:
        raise ValueError('regularizeIterations must be between 0 and 300')
    if symmetrize not in ('mean', 'median', 'max'):
        raise ValueError('symmetrize must be mean, median or max')
    if not (0 <= shape_weight <= 5):
        raise ValueError('shapeWeight must be in range 0 to 5')
    fixed = _fixed_points(symmetry, rotations)
    # Euler's theorem for a triangulated genus-zero surface: F = 2V - 4.
    # Each seed adds |G| vertices; fixed axial vertices account for the rest.
    target_total = panels * len(rotations)
    num_seeds = max(1, round((target_total + 4 - 2*len(fixed)) / (2*len(rotations))))
    if num_seeds > 160:
        raise ValueError('Requested mesh is too large for selectable panel models')

    for attempt in range(5):
        seed0 = _seed_directions(rotations, fixed, num_seeds,
                                 phase + attempt * 13.731)
        dirs0, orbit_indices = _build_orbits(fixed, seed0, rotations)
        faces = _triangulate(dirs0)
        if _check_topology(dirs0, faces, rotations):
            break
    else:
        raise ValueError('Could not create symmetric triangular connectivity. '
                         'Change phase or panels')

    # Fixed angular tangent basis, allowing two parameters per movable seed.
    tangent = []
    tangent2 = []
    for p in seed0:
        reference = np.array([0., 0., 1.]) if abs(p[2]) < 0.9 else np.array([1., 0., 0.])
        a = unit(np.cross(p, reference))
        tangent.append(a)
        tangent2.append(np.cross(p, a))
    tangent, tangent2 = np.array(tangent), np.array(tangent2)

    n_fixed_groups = len(orbit_indices) - num_seeds
    seed_groups = orbit_indices[n_fixed_groups:]     # vertex ids of each seed's orbit
    fixed_groups = orbit_indices[:n_fixed_groups]
    n_group = len(rotations)

    def _aggregate(r):
        if symmetrize == 'mean':
            return np.mean(r)
        if symmetrize == 'median':
            return np.median(r)
        return np.max(r)

    def seed_dirs(coeff):
        """Directions of every vertex orbit-by-orbit: (S, G, 3)."""
        c = np.asarray(coeff).reshape(-1, 2)
        seeds = unit(seed0 + c[:, 0, None]*tangent + c[:, 1, None]*tangent2)
        return unit(np.einsum('gij,sj->sgi', rotations, seeds).reshape(-1, 3)).reshape(-1, n_group, 3)

    def one_seed_dirs(index, c0, c1):
        """Orbit directions (G, 3) of a single seed with the given coefficients."""
        seed = unit((seed0[index] + c0*tangent[index] + c1*tangent2[index])[None, :])[0]
        return unit(np.einsum('gij,j->gi', rotations, seed))

    fixed_dirs = unit(np.asarray(fixed))
    fixed_r = ray_mask.radii(fixed_dirs)          # constant: the fixed vertices never move
    for group in fixed_groups:
        fixed_r[group] = _aggregate(fixed_r[group])

    def radii_of(dirs):
        """Orbit-symmetrized radii for (S, G, 3) directions."""
        r = ray_mask.radii(dirs.reshape(-1, 3)).reshape(len(dirs), n_group)
        for k in range(len(r)):
            r[k] = _aggregate(r[k])
        return r

    def assemble(dirs, r):
        d = np.concatenate((fixed_dirs, dirs.reshape(-1, 3)), axis=0)
        rr = np.concatenate((fixed_r, r.reshape(-1)))
        return ray_mask.center + d * rr[:, None]

    def scene_vertices(coeff):
        dirs = seed_dirs(coeff)
        return assemble(dirs, radii_of(dirs))

    initial_coeff = np.zeros(2*num_seeds)
    initial_vertices = scene_vertices(initial_coeff)
    initial_areas, _, _, _ = _mesh_geometry(initial_vertices, faces)
    cv_before = _cv(initial_areas)
    final_coeff = initial_coeff
    optimizer_success = False
    optimizer_message = 'disabled'
    if regularize_iterations:
        def loss_of(xyz, coeff):
            try:
                areas, centers, normals, quality = _mesh_geometry(xyz, faces)
            except ValueError:
                return 1.e8
            if np.min(areas) < 1.e-6:
                return 1.e7
            log_area = np.log(areas)
            variance = np.mean((log_area - np.mean(log_area))**2)
            # Shape regularization; penalizes long skinny panels.
            shape_loss = np.mean((1.0 / np.maximum(quality, 0.02) - 1.0)**2)
            # Radial star-shape outward constraint, including nonconvex contours.
            alignment = np.einsum('ij,ij->i', normals, centers-ray_mask.center)
            fold_penalty = np.mean(np.maximum(0, -alignment / np.sqrt(areas))**2)
            return (variance + shape_weight*shape_loss + 4*fold_penalty
                    + 0.005*np.mean(np.asarray(coeff)**2))

        bounds = np.array([(-0.65, 0.65)] * len(initial_coeff))
        step0 = np.sqrt(np.finfo(float).eps)

        def loss_and_gradient(coeff):
            """Loss and forward-difference gradient (same steps scipy would use).

            Moving one seed only moves that seed's own orbit of vertices, so each
            difference re-samples the mask along |G| rays instead of all of them.
            All the perturbed orbits are sampled in one batch.
            """
            coeff = np.asarray(coeff, dtype=float)
            try:
                dirs = seed_dirs(coeff)
                r = radii_of(dirs)
            except ValueError:          # a ray missed the mask: reject this point
                return 1.e8, np.zeros(len(coeff))
            xyz = assemble(dirs, r)
            f0 = loss_of(xyz, coeff)
            h = step0 * np.where(coeff >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(coeff))
            xh = coeff + h
            flip = (xh < bounds[:, 0]) | (xh > bounds[:, 1])
            h[flip] = -h[flip]
            xh = coeff + h
            dx = xh - coeff
            pert_dirs = np.empty((len(coeff), n_group, 3))
            for q in range(len(coeff)):
                c2 = coeff[2*(q//2):2*(q//2)+2].copy()
                c2[q % 2] = xh[q]
                pert_dirs[q] = one_seed_dirs(q // 2, c2[0], c2[1])
            try:
                pert_r = radii_of(pert_dirs)
            except ValueError:          # rare: evaluate one by one, rejecting failures
                pert_r = np.full((len(coeff), n_group), np.nan)
                for q in range(len(coeff)):
                    try:
                        pert_r[q] = radii_of(pert_dirs[q][None])[0]
                    except ValueError:
                        pass
            grad = np.empty(len(coeff))
            for q in range(len(coeff)):
                cq = coeff.copy()
                cq[q] = xh[q]
                if np.isnan(pert_r[q]).any():
                    grad[q] = (1.e8 - f0) / dx[q]
                    continue
                vq = xyz.copy()
                vq[seed_groups[q // 2]] = ray_mask.center + pert_dirs[q] * pert_r[q][:, None]
                grad[q] = (loss_of(vq, cq) - f0) / dx[q]
            return f0, grad

        opt = minimize(loss_and_gradient, initial_coeff, jac=True, method='L-BFGS-B',
                       bounds=[(-0.65, 0.65)]*len(initial_coeff),
                       options={'maxiter': regularize_iterations, 'ftol': 1.e-9})
        optimizer_success = bool(opt.success)
        optimizer_message = str(opt.message)
        # Optimization is useful only if it improves area CV and does not
        # introduce inverted triangles.
        candidate_xyz = scene_vertices(opt.x)
        candidate_a, candidate_c, candidate_n, _ = _mesh_geometry(candidate_xyz, faces)
        if (_cv(candidate_a) < cv_before and
                np.min(np.einsum('ij,ij->i', candidate_n,
                                 candidate_c-ray_mask.center)) > 0):
            final_coeff = opt.x

    vertices = scene_vertices(final_coeff)
    areas, centers, normals, quality = _mesh_geometry(vertices, faces)
    # Fixed connectivity must also remain non-self-overlapping with all
    # face normals facing away from the chosen symmetry centre.
    if np.min(np.einsum('ij,ij->i', normals, centers-ray_mask.center)) <= 0:
        raise ValueError('Radial projection produced inverted panels. '
                         'Try another phase, fewer panels or different mask.')
    dirs_final = unit(vertices-ray_mask.center)
    if not _check_topology(dirs_final, faces, rotations):
        raise ValueError('Symmetry/topology validation failed after regularization')
    ids = _unit_assignments(vertices, faces, symmetry, rotations, ray_mask.center)
    return MeshResult(vertices, faces, areas, centers, normals, ids,
                      symmetry, cv_before, _cv(areas), initial_vertices,
                      optimizer_success, optimizer_message,
                      center=np.array(ray_mask.center, dtype=float),
                      rotations=np.asarray(rotations, dtype=float))


# ---------------------------------------------------------------------------
# Vertex analysis: convex tips, deep concave pits and symmetry-axis vertices.
#
# Everything here is a property of the MESH (angles between neighbouring
# panels), not of the shape radius, so it is independent of shape size.
# All quantities are averaged over each symmetry orbit, and ties are broken by
# orbit id (never by raw vertex index), so the result is exactly symmetric and
# deterministic.
# ---------------------------------------------------------------------------

VERTEX_PLAIN, VERTEX_CONVEX, VERTEX_CONCAVE = 0, 1, 2
_SAME = 1.0e-6      # tolerance (degrees) for treating two scores as equal


@dataclass
class VertexAnalysis:
    normals: np.ndarray          # (V,3) outward, angle-weighted vertex normals
    convexity: np.ndarray        # (V,) mean signed dihedral angle, degrees (+ = convex)
    reference: float             # median convexity over the mesh (degrees)
    excess: np.ndarray           # convexity - reference (what the thresholds act on)
    orbit_ids: np.ndarray        # (V,) lowest vertex index in each symmetry orbit
    on_axis: np.ndarray          # (V,) bool, fixed by a non-identity rotation
    pinned: np.ndarray           # (V,) bool, pole vertices the mesher pins (C1/D1: not real axes)
    units: np.ndarray            # (V,) symmetry unit (0-based); -1 for axis vertices
    candidate: np.ndarray        # (V,) VERTEX_* before local-maximum suppression
    kind: np.ndarray             # (V,) VERTEX_* after suppression
    neighbours: list             # per-vertex sorted neighbour indices
    suppressed_faces: np.ndarray # (F,) bool, panel shapes replaced by a concave vertex shape
    convex_angle: float
    concave_angle: float
    absolute: bool = False       # thresholds act on convexity itself, not on the excess over the median
    local_maxima: bool = False   # candidates were thinned to local extrema among their neighbours


def _vertex_geometry(vertices, faces, face_normals):
    """Angle-weighted vertex normals, mean signed dihedral angle, adjacency."""
    nv = len(vertices)
    normals = np.zeros((nv, 3))
    for c in range(3):
        a = vertices[faces[:, (c + 1) % 3]] - vertices[faces[:, c]]
        b = vertices[faces[:, (c + 2) % 3]] - vertices[faces[:, c]]
        cosang = np.einsum('ij,ij->i', a, b) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), _EPS)
        weight = np.arccos(np.clip(cosang, -1., 1.))
        np.add.at(normals, faces[:, c], weight[:, None] * face_normals)
    normals = unit(normals)

    edge_faces = {}
    for fi, f in enumerate(faces):
        for c in range(3):
            a, b = int(f[c]), int(f[(c + 1) % 3])
            edge_faces.setdefault((min(a, b), max(a, b)), []).append((fi, int(f[(c + 2) % 3])))
    sum_beta = np.zeros(nv)
    sum_len = np.zeros(nv)
    nbrs = [set() for _ in range(nv)]
    for (a, b), fl in sorted(edge_faces.items()):
        if len(fl) != 2:
            raise ValueError('Mesh is not a closed surface; cannot analyse vertices')
        (f1, o1), (f2, o2) = fl
        n1, n2 = face_normals[f1], face_normals[f2]
        angle = math.degrees(math.acos(max(-1., min(1., float(n1 @ n2)))))
        # Other face's far vertex behind this face's plane => convex edge.
        sign = 1. if float((vertices[o2] - vertices[a]) @ n1) < 0 else -1.
        length = float(np.linalg.norm(vertices[a] - vertices[b]))
        for v in (a, b):
            sum_beta[v] += sign * angle * length
            sum_len[v] += length
        nbrs[a].add(b)
        nbrs[b].add(a)
    return (normals, sum_beta / np.maximum(sum_len, _EPS),
            [sorted(n) for n in nbrs])


def _vertex_orbits(dirs, rotations, tol=1e-5):
    tree = cKDTree(dirs)
    image = np.empty((len(rotations), len(dirs)), dtype=int)
    for g, r in enumerate(rotations):
        dist, idx = tree.query(dirs @ r.T)
        if np.max(dist) > tol:
            raise ValueError('Mesh vertices are not point-group symmetric')
        image[g] = idx
    return image.min(axis=0), (image == np.arange(len(dirs))).sum(axis=0), image


def _vertex_units(dirs, symmetry, rotations, orbit_ids, on_axis, image):
    """One unit label per vertex such that every non-axis orbit has exactly
    one member in each unit (so selecting one unit never duplicates a vertex).

    Cyclic/dihedral: azimuthal sector, same convention as the panels.  If that
    ever fails the one-per-orbit test (vertex sitting exactly on a dihedral
    2-fold axis), or for polyhedral groups, fall back to the index of the first
    group operator that maps the orbit's lowest-index member onto the vertex.
    """
    s = symmetry.upper()
    nv, ng = len(dirs), len(rotations)
    units = np.full(nv, -1, dtype=int)
    n = int(s[1:]) if s[0] in 'CD' else 0
    if n:
        a = (np.arctan2(dirs[:, 1], dirs[:, 0]) + 2 * math.pi) % (2 * math.pi)
        units = np.floor((a + 1e-8) * n / (2 * math.pi)).astype(int) % n
        if s[0] == 'D':
            units = units + n * (dirs[:, 2] < -1e-8)
        ok = True
        for o in np.unique(orbit_ids[~on_axis]):
            members = np.flatnonzero(orbit_ids == o)
            if len(set(units[members].tolist())) != len(members) or len(members) != ng:
                ok = False
                break
        if ok:
            units[on_axis] = -1
            return units
    units = np.full(nv, -1, dtype=int)
    for o in np.unique(orbit_ids[~on_axis]):
        for g in range(ng - 1, -1, -1):          # smallest g wins (assigned last)
            units[image[g, o]] = g
    return units


def analyze_vertices(result, convex_angle=-5., concave_angle=33., absolute=False, local_maxima=False):
    """Classify mesh vertices.  Angles are in degrees, relative to the mesh median.

    convexity  = edge-length-weighted mean of the signed dihedral angles of the
                 edges meeting at the vertex (+ for ridges/tips, - for valleys/pits).
    excess     = convexity - median(convexity).  The median removes the
                 baseline curvature of the mesh (a coarse mesh of a smooth
                 sphere has a non-zero dihedral everywhere), so the thresholds
                 mean "this much sharper than a typical vertex" and hardly
                 depend on the panel count.
    A vertex is a convex tip if excess >= convex_angle and a deep concave pit if
    -excess >= concave_angle.  With local_maxima=True (opt-in) a candidate is kept only if
    no directly connected neighbour of the same type scores higher, i.e. one shape per
    cluster of flagged vertices rather than one per flagged vertex.

    The two scales are NOT comparable: a closed, mostly convex surface has a positive
    median (tens of degrees), so a concave vertex must travel from the median down through
    zero and below (excess = convexity - median, large and negative) while a convex tip only
    sits a little above the median.  Concave thresholds are therefore naturally much larger
    than convex ones.  Thresholds may be zero or negative (a negative convex_angle accepts
    every local maximum below the median too).  With absolute=True the median is not
    subtracted: convex if convexity >= convex_angle degrees, concave if convexity <=
    -concave_angle degrees.
        """
    if not (np.isfinite(convex_angle) and np.isfinite(concave_angle)):
        raise ValueError('convexAngle and concaveAngle must be finite (degrees)')
    vertices, faces = result.vertices, result.faces
    center = np.zeros(3) if result.center is None else result.center
    rotations = symmetry_matrices(result.symmetry) if result.rotations is None else result.rotations
    nv = len(vertices)
    normals, convexity, nbrs = _vertex_geometry(vertices, faces, result.normals)
    dirs = unit(vertices - center)
    orbit_ids, stab, image = _vertex_orbits(dirs, rotations)
    on_axis = stab > 1
    pinned = np.arange(nv) < len(_fixed_points(result.symmetry, rotations))

    # Orbit-average so symmetry-equivalent vertices score identically.
    orbit_mean = {o: float(np.mean(convexity[orbit_ids == o])) for o in np.unique(orbit_ids)}
    convexity = np.array([orbit_mean[o] for o in orbit_ids])
    reference = 0.0 if absolute else float(np.median(convexity))
    median = float(np.median(convexity))
    excess = convexity - reference
    # An axis vertex lies on a rotation axis: its normal must too.
    for v in np.flatnonzero(on_axis):
        normals[v] = dirs[v] if normals[v] @ dirs[v] > 0 else -dirs[v]

    candidate = np.full(nv, VERTEX_PLAIN, dtype=int)
    candidate[excess >= convex_angle] = VERTEX_CONVEX
    candidate[-excess >= concave_angle] = VERTEX_CONCAVE
    score = np.abs(excess)
    kind = candidate.copy()
    if local_maxima:        # opt-in: one shape per feature, not one per flagged vertex
        for v in np.flatnonzero(candidate != VERTEX_PLAIN):
            for u in nbrs[v]:
                if candidate[u] != candidate[v] or orbit_ids[u] == orbit_ids[v]:
                    continue
                if (score[u] > score[v] + _SAME or
                        (abs(score[u] - score[v]) <= _SAME and orbit_ids[u] < orbit_ids[v])):
                    kind[v] = VERTEX_PLAIN
                    break

    suppressed = np.zeros(len(faces), dtype=bool)
    for v in np.flatnonzero(kind == VERTEX_CONCAVE):
        suppressed[np.any(faces == v, axis=1)] = True
    units = _vertex_units(dirs, result.symmetry, rotations, orbit_ids, on_axis, image)
    return VertexAnalysis(normals, convexity, reference, excess, orbit_ids, on_axis,
                          pinned, units, candidate, kind, nbrs, suppressed,
                          float(convex_angle), float(concave_angle), bool(absolute),
                          bool(local_maxima))


def select_vertex_shapes(analysis, mode='unit', unit_number=1, axis_shapes=True,
                         pole_shapes=False):
    """Vertex indices that get a shape; exactly one per symmetry orbit member
    for mode 'unit' (axis vertices are unique already and always included)."""
    if mode == 'selected':
        return []
    wanted = (analysis.kind != VERTEX_PLAIN)
    if axis_shapes:
        wanted = wanted | analysis.on_axis
    else:
        wanted = wanted & ~analysis.on_axis
    if pole_shapes:     # pinned poles that are not on a real axis (C1, D1)
        wanted = wanted | (analysis.pinned & ~analysis.on_axis)
    if mode == 'unit':
        wanted = wanted & (analysis.on_axis | (analysis.units == unit_number - 1))
    return np.flatnonzero(wanted).tolist()


_VERTEX_COLORS = {            # RGB, used for debug markers and shapes
    'plain': (150, 150, 150),
    'convex': (255, 120, 20),
    'convex_dropped': (255, 205, 150),
    'concave': (190, 60, 235),
    'concave_dropped': (225, 175, 245),
    'axis': (250, 225, 20),
    'pole': (80, 225, 200),
}


def vertex_label(analysis, v):
    if analysis.on_axis[v]:
        return 'axis'
    if analysis.kind[v] == VERTEX_CONVEX:
        return 'convex'
    if analysis.kind[v] == VERTEX_CONCAVE:
        return 'concave'
    if analysis.pinned[v] and analysis.candidate[v] == VERTEX_PLAIN:
        return 'pole'
    if analysis.candidate[v] == VERTEX_CONVEX:
        return 'convex_dropped'
    if analysis.candidate[v] == VERTEX_CONCAVE:
        return 'concave_dropped'
    return 'plain'


def create_vertex_debug_model(session, mesh_root, result, analysis, axis_shapes=True):
    """Octahedral markers on every mesh vertex, coloured by vertex type."""
    from chimerax.core.models import Surface
    edge = float(np.mean(np.linalg.norm(
        result.vertices[result.faces[:, 0]] - result.vertices[result.faces[:, 1]], axis=1)))
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    octa_f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                       [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int32)
    all_v, all_f, all_n, all_c = [], [], [], []
    for v in range(len(result.vertices)):
        label = vertex_label(analysis, v)
        size = edge * (0.05 if label == 'plain' else 0.16)
        base = len(all_v)
        all_v.extend(result.vertices[v] + size * octa)
        all_n.extend(octa)
        all_f.extend(octa_f + base)
        all_c.extend([_VERTEX_COLORS[label] + (255,)] * 6)
    m = Surface('Vertex types (debug)', session)
    m.SESSION_SAVE_DRAWING = True
    m.set_geometry(np.asarray(all_v, np.float32), np.asarray(all_n, np.float32),
                   np.asarray(all_f, np.int32))
    m.vertex_colors = np.asarray(all_c, np.uint8)
    m.auto_focus_not_shape = True
    m.auto_focus_vertex_analysis = analysis
    session.models.add([m], parent=mesh_root)
    return m


def _kept_text(a, which, word):
    found = int(np.sum(a.candidate == which))
    if not a.local_maxima:
        return '%d vertices flagged' % found
    return '%d candidates, %d kept as local %s (localMaxima true)' % (
        found, int(np.sum(a.kind == which)), word)


def describe_vertex_analysis(result, analysis, n_vertex_shapes, n_removed):
    a = analysis
    count = lambda arr, val: int(np.sum(arr == val))
    median = float(np.median(a.convexity))
    convex_abs = a.reference + a.convex_angle          # convexity level that triggers
    concave_abs = a.reference - a.concave_angle
    mode = ('absolute' if a.absolute else 'relative to the median %.1f deg' % median)
    lines = ['Vertex analysis (%d vertices; angles %s): mean dihedral angle per vertex %.1f..%.1f deg '
             '(median %.1f); %d vertices are concave on average (< 0).' %
             (len(a.convexity), mode, a.convexity.min(), a.convexity.max(), median,
              int(np.sum(a.convexity < 0))),
             '  convex : dihedral >= %.1f deg (convexAngle %.1f): %s' %
             (convex_abs, a.convex_angle, _kept_text(a, VERTEX_CONVEX, 'maxima')),
             '  concave: dihedral <= %.1f deg (concaveAngle %.1f): %s' %
             (concave_abs, a.concave_angle, _kept_text(a, VERTEX_CONCAVE, 'minima')),
             '  on symmetry axis: %d; vertex shapes placed: %d; panel shapes replaced: %d' %
             (int(a.on_axis.sum()), n_vertex_shapes, n_removed)]
    if not a.absolute and concave_abs > 0:
        lines.append('  note: concaveAngle %.1f is below the median, so "concave" vertices are still '
                     'convex on average (dihedral > 0); use absoluteAngles true to set thresholds '
                     'on the dihedral angle itself.' % a.concave_angle)
    return '\n'.join(lines)


def _area_color(value, mean):
    """Blue below mean, green near mean, red above; RGBA uint8."""
    relative = value/max(mean, _EPS)
    if relative <= 1:
        t = max(0., min(1., relative/1.0))
        a, b = np.array([40,110,240]), np.array([50,200,105])
    else:
        t = max(0., min(1., (relative-1.0)/0.65))
        a, b = np.array([50,200,105]), np.array([235,65,55])
    return tuple(np.asarray(a*(1-t)+b*t, dtype=np.uint8).tolist() + [255])


def _show_normals(session, parent, result):
    from chimerax.core.models import Surface
    length = max(1., math.sqrt(float(np.mean(result.areas))) * 0.38)
    all_v, all_t = [], []
    for c, n in zip(result.centers, result.normals):
        ref = np.array([0.,0.,1.]) if abs(n[2]) < 0.9 else np.array([1.,0.,0.])
        t = unit(np.cross(ref, n))
        b = np.cross(n,t)
        w = length * 0.065
        v0 = c + w*t
        v1 = c + w*(-0.5*t+0.8660254*b)
        v2 = c + w*(-0.5*t-0.8660254*b)
        tip = c + length*n
        idx = len(all_v)
        all_v.extend((v0,v1,v2,tip))
        all_t.extend(((idx,idx+1,idx+3),(idx+1,idx+2,idx+3),
                      (idx+2,idx,idx+3)))
    v = np.asarray(all_v, dtype=np.float32)
    f = np.asarray(all_t, dtype=np.int32)
    # Each vertex belongs to one arrow; its outward direction is sufficient.
    arrow_dirs = np.repeat(result.normals, 4, axis=0).astype(np.float32)
    s = Surface('outward normals (debug)', session)
    s.SESSION_SAVE_DRAWING = True
    s.set_geometry(v, arrow_dirs, f)
    s.color = (250, 190, 20, 255)
    s.auto_focus_not_shape = True
    session.models.add([s], parent=parent)


def create_chimerax_models(session, mask_volume, result, color_by_area=True,
                           panel_models=True, show_normals=False):
    """Create independently selectable panel Surface models in a hierarchy."""
    from chimerax.core.models import Model, Surface
    root = Model('Auto focus mesh %s %s' % (mask_volume.name, result.symmetry), session)
    # Tag only the model created by this command; don't delete arbitrary surfaces.
    root.auto_focus_mask_source = mask_volume
    root.auto_focus_result = result
    session.models.add([root])
    mean_area = float(np.mean(result.areas))
    if panel_models:
        groups = {}
        for group_id in np.unique(result.unit_ids):
            g = Model('Symmetry unit %d (%d panels)' %
                      (group_id+1, np.sum(result.unit_ids == group_id)), session)
            session.models.add([g], parent=root)
            groups[int(group_id)] = g
        counters = {gid:0 for gid in groups}
        pending = {gid: [] for gid in groups}      # added once per group (much faster)
        for index, f in enumerate(result.faces):
            gid = int(result.unit_ids[index])
            counters[gid] += 1
            name = 'Panel %03d | %.1f A^2' % (index+1, result.areas[index])
            model = Surface(name, session)
            model.SESSION_SAVE_DRAWING = True
            v = np.ascontiguousarray(result.vertices[f], dtype=np.float32)
            n = np.tile(result.normals[index], (3,1)).astype(np.float32)
            model.set_geometry(v, n, np.array([[0,1,2]], dtype=np.int32))
            model.display_style = model.Mesh
            model.color = (_area_color(result.areas[index], mean_area)
                           if color_by_area else (75, 200, 240, 255))
            model.auto_focus_panel_index = index
            model.auto_focus_not_shape = True
            model.auto_focus_panel_center = result.centers[index].copy()
            model.auto_focus_panel_normal = result.normals[index].copy()
            model.auto_focus_panel_area = float(result.areas[index])
            pending[gid].append(model)
        for gid, models in pending.items():
            session.models.add(models, parent=groups[gid])
    else:
        model = Surface('Full mesh (%d triangles)' % len(result.faces), session)
        model.SESSION_SAVE_DRAWING = True
        tri = result.vertices[result.faces].reshape(-1,3).astype(np.float32)
        face_n = np.repeat(result.normals,3,axis=0).astype(np.float32)
        indices = np.arange(len(tri), dtype=np.int32).reshape(-1,3)
        model.set_geometry(tri, face_n, indices)
        model.display_style = model.Mesh
        model.auto_focus_not_shape = True
        if color_by_area:
            model.vertex_colors = np.asarray([
                _area_color(a, mean_area) for a in np.repeat(result.areas,3)],
                dtype=np.uint8)
        else:
            model.color = (75, 200, 240, 255)
        session.models.add([model], parent=root)
    if show_normals:
        _show_normals(session, root, result)
    return root


def auto_focus_mesh_mask(session, mask, symmetry='C1', panels=None, level=0.5,
                         phase=0.0, regularize_iterations=30,
                         shape_weight=0.12, symmetrize='mean',
                         sample_step=None, color_by_area=True,
                         panel_models=True, show_normals=False, replace=True,
                         separation=None):
    """Registered ChimeraX command. The first argument is a single volume.

    Mesh coarseness is either 'panels' (target per symmetry unit) or, more
    portably, 'separation': the wanted centre-to-centre spacing in Angstroms
    of neighbouring panels (and therefore of the shapes placed on them).
    """
    from chimerax.core.errors import UserError
    if len(mask) != 1:
        raise UserError('Supply exactly one mask map, e.g. mask #2')
    if panels is not None:
        separation = None       # an explicit panel count overrides the (default) separation
    m = mask[0]
    session.logger.status('Auto focus: sampling mask and meshing...', log=True)
    area = None
    try:
        sampler = RayMask.from_volume(m, level=level, sample_step=sample_step)
        options = dict(phase=phase, regularize_iterations=regularize_iterations,
                       shape_weight=shape_weight, symmetrize=symmetrize)
        if separation is not None:
            result, area, _ = build_mesh_for_separation(sampler, symmetry, separation, **options)
        else:
            result = build_mesh(sampler, symmetry=symmetry,
                                panels=16 if panels is None else panels, **options)
    except (ValueError, np.linalg.LinAlgError) as err:
        raise UserError('auto focus mesh: %s' % err)
    # Delete prior mesh from *same* mask only after new geometry succeeded.
    if replace:
        for model in list(session.models.list()):
            if getattr(model, 'auto_focus_mask_source', None) is m:
                session.models.close([model])
    root = create_chimerax_models(session, m, result, color_by_area,
                                 panel_models, show_normals)
    unit_counts = np.bincount(result.unit_ids, minlength=len(symmetry_matrices(symmetry)))
    message = ('Auto focus mesh #%s: %d triangles; %d symmetry units; '
               'panels/unit %s; area mean %.1f A^2; CV %.1f%% -> %.1f%%; '
               'area max/min %.2f; optimizer: %s') % (
                root.id_string, len(result.faces), len(unit_counts),
                ','.join(str(int(x)) for x in unit_counts),
                np.mean(result.areas), result.area_cv_before*100,
                result.area_cv_after*100, np.max(result.areas)/np.min(result.areas),
                result.optimizer_message)
    session.logger.info(message)
    session.logger.status(message)
    spacing = mesh_spacing(result)
    if area is None:
        area = float(np.sum(result.areas))
    session.logger.info('Mesh surface area %.0f A^2; neighbouring panel centres %.1f A apart '
                        '(median) -> shapes will be ~%.1f A apart. Pixel size %.2f A.' %
                        (area, spacing, spacing, float(np.min(np.linalg.norm(sampler.basis, axis=0)))))
    if separation is not None and abs(spacing / separation - 1) > 0.2:
        counts = achievable_panel_counts(symmetry, symmetry_matrices(symmetry.upper()))
        near = [c for c in counts if c >= 4][:40]
        steps = ', '.join('%d panels = %.0f A' % (c, math.sqrt(area / (AREA_PER_SPACING2 * c)))
                          for c in sorted(near, key=lambda c: abs(
                              math.sqrt(area / (AREA_PER_SPACING2 * c)) - separation))[:4])
        session.logger.warning('Requested separation %.1f A but achieved %.1f A: %s symmetry can only '
                               'make discrete mesh sizes. Nearest options: %s.' %
                               (separation, spacing, symmetry.upper(), steps))
    if separation is not None and separation < 4 * float(np.min(np.linalg.norm(sampler.basis, axis=0))):
        session.logger.warning('separation is under 4 pixels; the mesh would follow voxel noise.')
    if result.area_cv_after > 0.20:
        session.logger.warning('Panels vary in area by >20% CV; consider a '
                               'different phase, panel count or more regularization.')
    return root





def _focus_shape_frame(normal):
    """Right-handed rotation with local z along the outward panel normal."""
    z = unit(normal)
    ref = np.array([0., 0., 1.]) if abs(z[2]) < .9 else np.array([1., 0., 0.])
    x = unit(np.cross(ref, z))
    return np.column_stack((x, np.cross(z, x), z))


def _focus_sphere_geometry(triangles):
    """Deterministic UV sphere; return vertices and outward triangles."""
    rings = max(6, int(math.sqrt(triangles / 2)))
    segments = max(12, int(math.ceil(triangles / (2 * rings))))
    verts = [[0., 0., 1.]]
    for j in range(1, rings):
        theta = math.pi * j / rings
        for k in range(segments):
            phi = 2 * math.pi * k / segments
            verts.append([math.sin(theta)*math.cos(phi),
                          math.sin(theta)*math.sin(phi), math.cos(theta)])
    south = len(verts)
    verts.append([0., 0., -1.])
    faces = []
    for k in range(segments):
        faces.append((0, 1+k, 1+(k+1)%segments))
    for j in range(rings-2):
        a, b = 1+j*segments, 1+(j+1)*segments
        for k in range(segments):
            kn = (k+1)%segments
            faces.extend(((a+k, b+k, a+kn), (a+kn, b+k, b+kn)))
    base = 1+(rings-2)*segments
    for k in range(segments):
        faces.append((base+k, south, base+(k+1)%segments))
    vertices = np.asarray(verts, dtype=np.float32)
    triangles = np.asarray(faces, dtype=np.int32)
    # Enforce outward winding even if a ring convention changes.
    a,b,c = vertices[triangles[:,0]],vertices[triangles[:,1]],vertices[triangles[:,2]]
    flip = np.einsum('ij,ij->i',np.cross(b-a,c-a),a+b+c)<0
    triangles[flip,1],triangles[flip,2] = triangles[flip,2].copy(),triangles[flip,1].copy()
    return vertices, triangles


def auto_focus_shapes(session, mesh, mode='unit', unit=1, radius=40.,
                      axial_radius=55, overlap=15., transparency=70.,
                      triangles=512, replace=True, vertex_shapes=True,
                      convex_angle=-5., concave_angle=33., axis_shapes=True,
                      concave_removes_panels=True, show_vertices=True,
                      pole_shapes=False, absolute_angles=False, local_maxima=False):
    """Create movable ChimeraX Surface shapes from the mesh; no voxel processing."""
    from chimerax.core.errors import UserError
    from chimerax.core.models import Model, Surface
    from chimerax.geometry import Place

    result = getattr(mesh, 'auto_focus_result', None)
    if result is None:
        raise UserError('Supply the root Auto focus mesh model')
    axial = radius if axial_radius is None else axial_radius
    if not (radius > 0 and axial > 0 and 0 <= overlap <= 2*axial
            and 0 <= transparency <= 100 and 32 <= triangles <= 10000):
        raise UserError('Invalid radius, axialRadius, overlap, transparency or triangles')
    mode = mode.lower()
    if mode == 'all':
        panel_ids = list(range(len(result.faces)))
    elif mode == 'unit':
        panel_ids = np.flatnonzero(result.unit_ids == unit-1).tolist()
    elif mode == 'selected':
        selected = set(session.selection.models())
        panel_ids = sorted({int(m.auto_focus_panel_index)
                            for m in session.models.list()
                            if getattr(m, 'auto_focus_panel_index', None) is not None
                            and (m in selected or getattr(m, 'selected', False))
                            and m.id[:len(mesh.id)] == mesh.id})
    else:
        raise UserError('mode must be unit, all or selected')
    analysis = None
    vertex_ids, n_removed = [], 0
    if vertex_shapes or show_vertices:
        try:
            analysis = analyze_vertices(result, convex_angle, concave_angle, absolute_angles,
                                        local_maxima)
        except ValueError as err:
            raise UserError('auto focus shapes: %s' % err)
    if vertex_shapes:
        vertex_ids = select_vertex_shapes(analysis, mode, unit, axis_shapes, pole_shapes)
        if concave_removes_panels and mode != 'selected':
            keep = [i for i in panel_ids if not analysis.suppressed_faces[i]]
            n_removed = len(panel_ids) - len(keep)
            panel_ids = keep
    if not panel_ids and not vertex_ids:
        raise UserError('No matching mesh panels (check unit or selection)')
    # Close shapes made earlier for the same mask (also those of a replaced mesh).
    source = getattr(mesh, 'auto_focus_mask_source', None)
    old = [m for m in session.models.list()
           if getattr(m, 'auto_focus_shapes_mesh', None) is mesh
           or (source is not None and getattr(m, 'auto_focus_shapes_source', None) is source)]
    root = Model('Focus shapes (%d panels, %d vertices)' % (len(panel_ids), len(vertex_ids)), session)
    root.auto_focus_shapes_mesh = mesh
    root.auto_focus_shapes_source = source
    session.models.add([root])
    try:
        vertices, faces = _focus_sphere_geometry(int(triangles))
        radii = np.array([radius, radius, axial], dtype=float)
        local_vertices = (vertices*radii).astype(np.float32)
        local_normals = _normalize_vectors(vertices/radii).astype(np.float32)
        alpha = int(round(255*(1-transparency/100)))
        shape_name = 'Sphere' if abs(radius-axial) < 1e-8 else 'Ellipsoid'

        new_shapes = []     # added to the session in one call, not one by one

        def add_shape(name, anchor, normal, color, **attrs):
            normal = _normalize_vectors(normal)
            shape = Surface(name, session)
            shape.SESSION_SAVE_DRAWING = True
            shape.set_geometry(local_vertices.copy(), local_normals.copy(), faces.copy())
            shape.color = color + (alpha,)
            shape.auto_focus_shape_radii = tuple(float(v) for v in radii)
            for key, value in attrs.items():
                setattr(shape, key, value)
            center = anchor + (axial-overlap)*normal
            shape.scene_position = Place(matrix=np.column_stack((_focus_shape_frame(normal), center)))
            new_shapes.append(shape)

        for i in panel_ids:
            add_shape('%s panel %03d' % (shape_name, i+1), result.centers[i],
                      result.normals[i], (70, 195, 240), auto_focus_source_panel=int(i))
        for v in vertex_ids:
            label = vertex_label(analysis, v)
            add_shape('%s %s vertex %03d' % (shape_name, label, v+1),
                      result.vertices[v], analysis.normals[v], _VERTEX_COLORS[label],
                      auto_focus_source_vertex=int(v), auto_focus_vertex_kind=label)
        session.models.add(new_shapes, parent=root)
        if show_vertices:
            for m in list(session.models.list()):
                if getattr(m, 'auto_focus_vertex_analysis', None) is not None and m.parent is mesh:
                    session.models.close([m])
            create_vertex_debug_model(session, mesh, result, analysis, axis_shapes)
    except Exception:
        session.models.close([root])
        raise
    if replace and old:
        session.models.close(old)
    spacing = mesh_spacing(result)
    footprint = radius * math.sqrt(max(0.0, 1.0 - ((axial - overlap) / axial) ** 2))
    factor = footprint * math.sqrt(3.0) / spacing
    session.logger.info('Shape footprint on the surface plane: radius %.1f A; panel-shape spacing %.1f A; '
                        'coverage factor %.2f (>= 1 covers a flat surface; try separation <= %.0f A '
                        'or a larger radius/overlap if below 1).' %
                        (footprint, spacing, factor, footprint * math.sqrt(3.0)))
    if analysis is not None:
        session.logger.info(describe_vertex_analysis(result, analysis, len(vertex_ids), n_removed))
        if show_vertices:
            session.logger.info('Vertex marker colours: orange=convex tip, purple=concave pit, '
                                'yellow=on symmetry axis, teal=pinned pole (C1/D1, no shape unless poleShapes true), pale orange/purple=flagged but dropped '
                                '(not a local extremum), grey=ordinary vertex.')
    session.logger.info('Auto focus shapes #%s: %d editable shapes (%d panel, %d vertex); '
                        'radius %.1f A, axialRadius %.1f A, overlap %.1f A; review before '
                        'mask creation.' % (root.id_string, len(panel_ids) + len(vertex_ids),
                                            len(panel_ids), len(vertex_ids), radius, axial, overlap))
    return root


def auto_focus_masks(session, mask, symmetry='C1', panels=None, level=.5,
                     phase=0., regularize_iterations=30, shape_weight=.12,
                     symmetrize='mean', sample_step=None, color_by_area=True,
                     show_normals=False, mode='unit', unit=1, radius=40.,
                     axial_radius=55, overlap=15., transparency=70.,
                     triangles=512, replace=True, vertex_shapes=True,
                     convex_angle=-5., concave_angle=33., axis_shapes=True,
                     concave_removes_panels=True, show_vertices=True,
                     pole_shapes=False, separation=28, absolute_angles=False,
                     local_maxima=False):
    """One-step symmetric mesh + editable sphere/ellipsoid placement."""
    mesh = auto_focus_mesh_mask(session, mask, symmetry=symmetry, panels=panels,
             level=level, phase=phase, regularize_iterations=regularize_iterations,
             shape_weight=shape_weight, symmetrize=symmetrize,
             sample_step=sample_step, color_by_area=color_by_area,
             panel_models=True, show_normals=show_normals, replace=replace,
             separation=separation)
    shapes = auto_focus_shapes(session, mesh, mode=mode, unit=unit, radius=radius,
             axial_radius=axial_radius, overlap=overlap,
             transparency=transparency, triangles=triangles, replace=replace,
             vertex_shapes=vertex_shapes, convex_angle=convex_angle,
             concave_angle=concave_angle, axis_shapes=axis_shapes,
             concave_removes_panels=concave_removes_panels,
             show_vertices=show_vertices, pole_shapes=pole_shapes,
             absolute_angles=absolute_angles, local_maxima=local_maxima)
    session.logger.info('Auto focus ready for review: mesh #%s; shapes #%s. '
                        'No volumetric masks created.' %
                        (mesh.id_string, shapes.id_string))
    return mesh, shapes

def register_command(logger):
    from chimerax.core.commands import (CmdDesc, register, IntArg, FloatArg,
                                         StringArg, BoolArg, ModelArg)
    from chimerax.map import MapsArg

    ''' #The following only needed for debugging
    desc = CmdDesc(required=[('mask', MapsArg)],
                   keyword=[('symmetry', StringArg), ('panels', IntArg),
                            ('level', FloatArg), ('phase', FloatArg),
                            ('regularize_iterations', IntArg),
                            ('shape_weight', FloatArg), ('symmetrize', StringArg),
                            ('sample_step', FloatArg), ('color_by_area', BoolArg),
                            ('panel_models', BoolArg), ('show_normals', BoolArg),
                            ('replace', BoolArg)],
                   synopsis='Create a symmetry-preserving area-regularized mask mesh')
    register('auto focus mesh mask', desc, auto_focus_mesh_mask, logger=logger)

    shape_desc = CmdDesc(required=[('mesh', ModelArg)],
        keyword=[('mode', StringArg), ('unit', IntArg), ('radius', FloatArg),
                 ('axial_radius', FloatArg), ('overlap', FloatArg),
                 ('transparency', FloatArg), ('triangles', IntArg),
                 ('replace', BoolArg)],
        synopsis='Place editable spheres or ellipsoids on mesh panels')
    register('auto focus shapes', shape_desc, auto_focus_shapes, logger=logger)
    '''
    combined_desc = CmdDesc(required=[('mask', MapsArg)],
        keyword=[('symmetry', StringArg), ('panels', IntArg),
                 ('level', FloatArg), ('phase', FloatArg),
                 ('regularize_iterations', IntArg), ('shape_weight', FloatArg),
                 ('symmetrize', StringArg), ('sample_step', FloatArg),
                 ('color_by_area', BoolArg), ('show_normals', BoolArg),
                 ('mode', StringArg), ('unit', IntArg), ('radius', FloatArg),
                 ('axial_radius', FloatArg), ('overlap', FloatArg),
                 ('transparency', FloatArg), ('triangles', IntArg),
                 ('replace', BoolArg), ('vertex_shapes', BoolArg),
                 ('convex_angle', FloatArg), ('concave_angle', FloatArg),
                 ('axis_shapes', BoolArg), ('concave_removes_panels', BoolArg),
                 ('show_vertices', BoolArg), ('pole_shapes', BoolArg),
                 ('separation', FloatArg), ('absolute_angles', BoolArg),
                 ('local_maxima', BoolArg)],
        synopsis='Create symmetric regularized mesh and reviewable focus shapes')
    register('auto focus masks', combined_desc, auto_focus_masks, logger=logger)






# ChimeraX executes an opened .py script with `session` in the globals.
if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)