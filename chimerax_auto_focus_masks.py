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
        self.r_samples = np.linspace(0.0, self.max_radius,
                                     int(math.ceil(self.max_radius / self.sample_step)) + 1)
        self.center_value = float(self.sample_values(self.center[None, :])[0])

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
    for k in range(count):
        tree = cKDTree(all_points)
        # A candidate's entire orbit must be sufficiently far from existing vertices.
        # This choice is deterministic; ties are resolved by candidate index.
        best_score = -1.
        best_orbit = None
        best_dir = None
        for i, p in enumerate(candidates):
            orbit = np.einsum('gij,j->gi', rotations, p)
            min_dist = float(np.min(tree.query(orbit, k=1)[0]))
            if min_dist > best_score:
                best_score, best_orbit, best_dir = min_dist, orbit, p
        chosen.append(best_dir)
        all_points = np.vstack((all_points, best_orbit))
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


def build_mesh(ray_mask, symmetry='C1', panels=16, phase=0.0,
               regularize_iterations=30, shape_weight=0.12,
               symmetrize='mean', rotations=None):
    """Return a full, exactly point-group-symmetric triangular mesh.

    'panels' is a target per symmetry copy: achievable counts are discrete.
    Optimization changes vertex directions, not faces, for stable panel IDs.
    """
    symmetry = symmetry.upper()
    rotations = symmetry_matrices(symmetry) if rotations is None else np.asarray(rotations)
    if panels < 4 or panels > 500:
        raise ValueError('panels must be between 4 and 500 per symmetry unit')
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

    def scene_vertices(coeff):
        c = np.asarray(coeff).reshape(-1, 2)
        seeds = unit(seed0 + c[:,0,None]*tangent + c[:,1,None]*tangent2)
        dirs, orbits = _build_orbits(fixed, seeds, rotations)
        r = ray_mask.radii(dirs)
        for group in orbits:
            if symmetrize == 'mean':
                avg = np.mean(r[group])
            elif symmetrize == 'median':
                avg = np.median(r[group])
            else:
                avg = np.max(r[group])
            r[group] = avg
        return ray_mask.center + dirs * r[:,None]

    initial_coeff = np.zeros(2*num_seeds)
    initial_vertices = scene_vertices(initial_coeff)
    initial_areas, _, _, _ = _mesh_geometry(initial_vertices, faces)
    cv_before = _cv(initial_areas)
    final_coeff = initial_coeff
    optimizer_success = False
    optimizer_message = 'disabled'
    if regularize_iterations:
        def loss(coeff):
            try:
                xyz = scene_vertices(coeff)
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

        opt = minimize(loss, initial_coeff, method='L-BFGS-B',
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
                      optimizer_success, optimizer_message)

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
            model.auto_focus_panel_center = result.centers[index].copy()
            model.auto_focus_panel_normal = result.normals[index].copy()
            model.auto_focus_panel_area = float(result.areas[index])
            session.models.add([model], parent=groups[gid])
    else:
        model = Surface('Full mesh (%d triangles)' % len(result.faces), session)
        model.SESSION_SAVE_DRAWING = True
        tri = result.vertices[result.faces].reshape(-1,3).astype(np.float32)
        face_n = np.repeat(result.normals,3,axis=0).astype(np.float32)
        indices = np.arange(len(tri), dtype=np.int32).reshape(-1,3)
        model.set_geometry(tri, face_n, indices)
        model.display_style = model.Mesh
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


def auto_focus_mesh_mask(session, mask, symmetry='C1', panels=16, level=0.5,
                         phase=0.0, regularize_iterations=30,
                         shape_weight=0.12, symmetrize='mean',
                         sample_step=None, color_by_area=True,
                         panel_models=True, show_normals=False, replace=True):
    """Registered ChimeraX command. The first argument is a single volume."""
    from chimerax.core.errors import UserError
    if len(mask) != 1:
        raise UserError('Supply exactly one mask map, e.g. mask #2')
    m = mask[0]
    session.logger.status('Auto focus: sampling mask and meshing...', log=True)
    try:
        sampler = RayMask.from_volume(m, level=level, sample_step=sample_step)
        result = build_mesh(sampler, symmetry=symmetry, panels=panels, phase=phase,
                            regularize_iterations=regularize_iterations,
                            shape_weight=shape_weight, symmetrize=symmetrize)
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


def auto_focus_shapes(session, mesh, mode='unit', unit=1, radius=50.,
                      axial_radius=None, overlap=15., transparency=70.,
                      triangles=512, replace=True):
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
    if not panel_ids:
        raise UserError('No matching mesh panels (check unit or selection)')
    old = [m for m in session.models.list()
           if getattr(m, 'auto_focus_shapes_mesh', None) is mesh]
    root = Model('Focus shapes (%d panels)' % len(panel_ids), session)
    root.auto_focus_shapes_mesh = mesh
    root.auto_focus_shapes_source = getattr(mesh, 'auto_focus_mask_source', None)
    session.models.add([root])
    try:
        vertices, faces = _focus_sphere_geometry(int(triangles))
        radii = np.array([radius, radius, axial], dtype=float)
        local_vertices = (vertices*radii).astype(np.float32)
        local_normals = _normalize_vectors(vertices/radii).astype(np.float32)
        alpha = int(round(255*(1-transparency/100)))
        for i in panel_ids:
            normal = _normalize_vectors(result.normals[i])
            center = result.centers[i] + (axial-overlap)*normal
            shape = Surface(('Sphere' if abs(radius-axial)<1e-8 else 'Ellipsoid')
                            + ' panel %03d' % (i+1), session)
            shape.SESSION_SAVE_DRAWING = True
            shape.set_geometry(local_vertices.copy(), local_normals.copy(), faces.copy())
            shape.color = (70, 195, 240, alpha)
            shape.auto_focus_shape_radii = tuple(float(v) for v in radii)
            shape.auto_focus_source_panel = int(i)
            session.models.add([shape], parent=root)
            frame = np.column_stack((_focus_shape_frame(normal), center))
            shape.scene_position = Place(matrix=frame)
    except Exception:
        session.models.close([root])
        raise
    if replace and old:
        session.models.close(old)
    session.logger.info('Auto focus shapes #%s: %d editable shapes; radius %.1f A, '
                        'axialRadius %.1f A, overlap %.1f A; review before mask creation.' %
                        (root.id_string, len(panel_ids), radius, axial, overlap))
    return root


def auto_focus_masks(session, mask, symmetry='C1', panels=16, level=.5,
                     phase=0., regularize_iterations=30, shape_weight=.12,
                     symmetrize='mean', sample_step=None, color_by_area=True,
                     show_normals=False, mode='unit', unit=1, radius=50.,
                     axial_radius=None, overlap=15., transparency=70.,
                     triangles=512, replace=True):
    """One-step symmetric mesh + editable sphere/ellipsoid placement."""
    mesh = auto_focus_mesh_mask(session, mask, symmetry=symmetry, panels=panels,
             level=level, phase=phase, regularize_iterations=regularize_iterations,
             shape_weight=shape_weight, symmetrize=symmetrize,
             sample_step=sample_step, color_by_area=color_by_area,
             panel_models=True, show_normals=show_normals, replace=replace)
    shapes = auto_focus_shapes(session, mesh, mode=mode, unit=unit, radius=radius,
             axial_radius=axial_radius, overlap=overlap,
             transparency=transparency, triangles=triangles, replace=replace)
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
                 ('replace', BoolArg)],
        synopsis='Create symmetric regularized mesh and reviewable focus shapes')
    register('auto focus masks', combined_desc, auto_focus_masks, logger=logger)






# ChimeraX executes an opened .py script with `session` in the globals.
if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)