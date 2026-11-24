"""Make TWO soft masks per shape: shape alone, and shape OR original mask.

Works with auto-focus ellipsoids, Map Eraser spheres and closed ChimeraX
'shape' command surfaces.  Shared softening implementation:
    chimerax_custom_utils.mask_utils.soften_binary

    focus mask create #1 shapes #15.1-3,6-7 width 12 saveMasks true
    focus mask create #5 shapes #15 width 12          # #5.1,#5.2,#5.3 paired with #15.1,#15.2,#15.3

One mask is used for every shape.  Several masks (e.g. #5, #5.1-3) must number exactly the
same as the shapes and are paired with them in model-ID order: first mask with first shape, etc.

If saving, by default only the LAST shape's combined volume remains open
(keepOneModel true). All requested output files are still written.
"""

from dataclasses import dataclass
from pathlib import Path
import os
import re
import numpy as np
from chimerax_custom_utils.mask_utils import soften_binary, soften_binary_cropped, soft_input_note


@dataclass
class Ellipsoid:
    center: np.ndarray
    axes: np.ndarray


def _descendants(session, root):
    rid = root.id
    return [m for m in session.models.list()
            if getattr(m, 'id', None) is not None and m.id[:len(rid)] == rid]


def _shape_ellipsoid(model):
    radii = getattr(model, 'auto_focus_shape_radii', None)
    if radii is None:
        radius = getattr(model, 'radius', None)
        if radius is not None and np.isscalar(radius):
            radii = (float(radius),) * 3
    if radii is None:
        return None
    radii = np.asarray(radii, dtype=float)
    if radii.shape != (3,) or not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError('Invalid ellipsoid radii for #%s' % model.id_string)
    p = np.asarray(model.scene_position.matrix, dtype=float)
    axes = p[:, :3] @ np.diag(radii)
    if abs(np.linalg.det(axes)) < 1e-10:
        raise ValueError('Singular scene transform for #%s' % model.id_string)
    return Ellipsoid(p[:, 3], axes)


def _grid_scene_transform(volume):
    grid = volume.data
    origin = np.asarray(grid.ijk_to_xyz((0, 0, 0)), dtype=float)
    basis = np.column_stack([
        np.asarray(grid.ijk_to_xyz(tuple(int(k == i) for k in range(3))), dtype=float) - origin
        for i in range(3)])
    pose = np.asarray(volume.scene_position.matrix, dtype=float)
    return pose[:, :3] @ origin + pose[:, 3], pose[:, :3] @ basis


def _raster_ellipsoid(shape_zyx, world_origin, world_basis, ellipsoid, chunk_depth=16):
    mask = np.zeros(shape_zyx, dtype=bool)
    inv = np.linalg.inv(world_basis)
    centre_index = inv @ (ellipsoid.center - world_origin)
    extent = np.linalg.norm(inv @ ellipsoid.axes, axis=1)
    lo = np.maximum(0, np.floor(centre_index - extent - 1).astype(int))
    hi = np.minimum(np.array(shape_zyx[::-1])-1,
                    np.ceil(centre_index + extent + 1).astype(int))
    if np.any(lo > hi):
        return mask
    transform = np.linalg.solve(ellipsoid.axes, world_basis)
    metric = transform.T @ transform
    x = np.arange(lo[0], hi[0]+1)[None, None, :] - centre_index[0]
    y = np.arange(lo[1], hi[1]+1)[None, :, None] - centre_index[1]
    for z0 in range(lo[2], hi[2]+1, chunk_depth):
        z1 = min(hi[2]+1, z0+chunk_depth)
        z = np.arange(z0, z1)[:, None, None] - centre_index[2]
        q = (metric[0, 0]*x*x + metric[1, 1]*y*y + metric[2, 2]*z*z
             + 2*metric[0, 1]*x*y + 2*metric[0, 2]*x*z
             + 2*metric[1, 2]*y*z)
        mask[z0:z1, lo[1]:hi[1]+1, lo[0]:hi[0]+1] |= (q <= 1.0)
    return mask


def _raster_surface(session, volume, surface):
    """ChimeraX native surface rasterization, for shape-command models.

    Uses a temporary, off-screen mask volume on the EXACT source map grid.
    The surface must enclose a volume: open sheets may give undefined interiors.
    """
    from chimerax.mask.maskcommand import ones_mask
    generated = ones_mask(session, [surface], on_grid=volume, full_map=True)
    if not generated:
        raise ValueError('ChimeraX could not voxelize surface #%s' % surface.id_string)
    temp = generated[0]
    try:
        binary = np.asarray(temp.data.matrix()) >= 0.5
        return binary.copy()
    finally:
        session.models.close([temp])


def _parse_model_ids(text):
    """#15, #15.1-3,6-7, #15.1,#16.2 and #15.1,15.3."""
    from chimerax.core.errors import UserError
    text = text.replace(' ', '')
    if not text.startswith('#'):
        raise UserError('shapes must begin with a model ID, e.g. #15.1-3,6-7')
    out, parent = [], None
    for token in text.split(','):
        match = re.fullmatch(r'(#?\d+(?:\.\d+)*)(?:-(#?\d+(?:\.\d+)*))?', token)
        if not match:
            raise UserError('Invalid shape specifier %s' % token)
        start, end = match.groups()
        if start.startswith('#'):
            parts = tuple(map(int, start[1:].split('.')))
            parent = parts[:-1]
        else:
            if parent is None:
                raise UserError('Missing model prefix in %s' % token)
            parts = parent + tuple(map(int, start.split('.')))
        if end is None:
            out.append(parts)
            continue
        end_parts = tuple(map(int, end.lstrip('#').split('.')))
        if len(end_parts) == 1:
            end_parts = parts[:-1] + end_parts
        if end_parts[:-1] != parts[:-1] or end_parts[-1] < parts[-1]:
            raise UserError('Invalid shape range %s' % token)
        if end_parts[-1] - parts[-1] > 10000:
            raise UserError('Range too large: %s' % token)
        out.extend(parts[:-1] + (i,) for i in range(parts[-1], end_parts[-1]+1))
    return list(dict.fromkeys(out))


def _is_shape(model):
    if getattr(model, 'auto_focus_not_shape', False):
        return False        # mesh panels, normals arrows, vertex debug markers
    if hasattr(model, 'auto_focus_shape_radii'):
        return True
    if getattr(model, 'radius', None) is not None:
        return True
    # Generic closed shape created by the ChimeraX `shape` command.
    from chimerax.core.models import Surface
    return isinstance(model, Surface) and getattr(model, 'vertices', None) is not None \
        and getattr(model, 'triangles', None) is not None and len(model.triangles) > 0


def _resolve_shapes(session, spec):
    from chimerax.core.errors import UserError
    by_id = {m.id: m for m in session.models.list() if getattr(m, 'id', None) is not None}
    found = {}
    for model_id in _parse_model_ids(spec):
        model = by_id.get(model_id)
        if model is None:
            raise UserError('Shape model #%s not found' % '.'.join(map(str, model_id)))
        # Parent root means all child shapes; exact child means that shape only.
        for m in _descendants(session, model):
            if _is_shape(m):
                found[m.id] = m
    if not found:
        raise UserError('No shape surfaces found for %s' % spec)
    return [found[i] for i in sorted(found)]


def _grid_like(source, values, name):
    from chimerax.map_data import ArrayGridData
    g = source.data
    return ArrayGridData(np.asarray(values, dtype=np.float32), origin=g.origin,
                         step=g.step, cell_angles=g.cell_angles,
                         rotation=g.rotation, symmetries=g.symmetries, name=name)


def _new_volume(session, source, data, name):
    from chimerax.map import volume_from_grid_data
    v = volume_from_grid_data(_grid_like(source, data, name), session,
                              style='surface', show_dialog=False)
    v.scene_position = source.scene_position
    v.display = False
    return v


def _save_volume(session, volume, path):
    from chimerax.core.commands import run
    # ChimeraX command parser accepts quoted Windows/Unix paths.
    qpath = '"' + str(path).replace('\\', '\\\\').replace('"', '\\"') + '"'
    run(session, 'save %s format mrc models #%s' % (qpath, volume.id_string))


def _shape_suffix(all_ids, model_id):
    """'_shape_16_03'-style suffix from a model id tuple.  Every sub-model number is
    zero-filled to the digits of the largest sibling number under the same parent, so
    names sort in model order even after wildcard expansion; the top-level number is
    left as it is."""
    parts = [str(model_id[0])]
    for k in range(1, len(model_id)):
        siblings = [i[k] for i in all_ids
                    if len(i) > k and i[:k] == tuple(model_id[:k])]
        width = len(str(max(siblings + [model_id[k]])))
        parts.append(str(model_id[k]).zfill(width))
    return '_shape_' + '_'.join(parts)


def _paths(source, model, file_root, sphere_append, full_append, all_ids=()):
    if file_root is None:
        original = getattr(source, 'path', None)
        if not original:
            raise ValueError('Input mask #%s has no source path: set fileRoot when saving' % source.id_string)
        stem = os.path.splitext(original)[0]
    else:
        root, ext = os.path.splitext(file_root)
        stem = root if ext.lower() in ('.mrc', '.map') else file_root
    model_suffix = _shape_suffix(all_ids, model.id)
    return Path(stem + model_suffix + sphere_append + '.mrc'), \
           Path(stem + model_suffix + full_append + '.mrc')


def plan_mask_pairing(n_masks, n_shapes):
    """Index of the mask used for each shape: one mask serves every shape, otherwise the
    masks and shapes must pair up one to one (in order).  Raises ValueError otherwise."""
    if n_masks == 1:
        return [0] * n_shapes
    if n_masks == n_shapes:
        return list(range(n_shapes))
    raise ValueError('Supply either 1 mask or as many masks as shapes: got %d masks and %d '
                     'shapes' % (n_masks, n_shapes))


def _id_list(models, limit=8):
    names = ['#' + m.id_string for m in models[:limit]]
    return ' '.join(names) + (' ...' if len(models) > limit else '')


class _MaskContext:
    """Everything derived from one input mask that is reused across shapes."""

    def __init__(self, session, source, level, keep_soft, label=''):
        self.session, self.source, self.level = session, source, level
        self.keep_soft, self.label = keep_soft, label
        self.origin, self.basis = _grid_scene_transform(source)
        self.raw = source.data.matrix()
        self.voxel_lengths = np.linalg.norm(self.basis, axis=0)[::-1]
        self._original = None
        self.soft_original = None

    @property
    def original(self):
        """Mask binarized at 'level' (None with keepSoft); made on first use."""
        if self.keep_soft:
            return None
        if self._original is None:
            self._original = np.asarray(self.raw >= self.level)
            note = soft_input_note(self.raw, self.level)
            if note:
                self.session.logger.warning(self.label + note +
                                            ' Or use keepSoft true to keep the original values untouched.')
        return self._original


def focus_mask_create(session, mask, shapes, level=0.95, extend=0.0, width=12.,
                      save_masks=False, file_root=None, sphere_append='_shape_only',
                      full_append='_plus_shape', keep_one_model=None,
                      keep_models=False, keep_soft=False):
    """Two independent outputs per selected shape, optionally written to MRC.

    Masks: one mask is used for every shape.  Several masks must be as many as the shapes
    and are paired with them in model-ID order (both sorted by ID), each shape being combined
    with its own mask on that mask's grid.  Any other count is an error.

    Retention policy:
      saveMasks true (default): retain LAST combined volume only
      saveMasks false (default): retain all results for interactive inspection
      keepOneModel false: close everything after save
      keepModels true: retain all results (overrides keepOneModel)

    The input mask enters the union in one of two ways:
      keepSoft false (default): binarized at 'level' then given extend/width like the
        shapes.  For an already-soft mask binarizing at 0.5 would dilate it by about
        half the width of its own edge, hence the high default level (0.95 gives
        about 0.14 x edge width).
      keepSoft true: the mask values (clipped to 0..1) are used untouched, so the
        original edge is preserved exactly and level, extend and width apply only
        to the shapes.
    """
    from chimerax.core.errors import UserError
    if not (np.isfinite(level) and np.isfinite(width) and np.isfinite(extend)
            and 0 <= level <= 1 and width >= 0):
        raise UserError('level must be 0..1, width >= 0, extend finite')
    if keep_one_model is None:
        keep_one_model = bool(save_masks)
    if keep_models:
        keep_one_model = False
    models = _resolve_shapes(session, shapes)
    masks = list({m.id: m for m in mask}.values())
    masks.sort(key=lambda m: tuple(m.id))
    try:
        pairing = plan_mask_pairing(len(masks), len(models))
    except ValueError as e:
        raise UserError('%s.  Masks: %s.  Shapes: %s.' % (e, _id_list(masks), _id_list(models)))
    multiple = len(masks) > 1
    all_ids = [tuple(m.id) for m in session.models.list() if getattr(m, 'id', None) is not None]
    outputs = []
    last_kept = None
    written = set()
    # Only the last result is ever kept in this mode, so earlier shapes are just
    # rasterized and checked; building their two full-size volumes is skipped.
    only_last = keep_one_model and not save_masks and not keep_models
    # For extend >= 0, soften(shape | original) == max(soften(shape), soften(original))
    # exactly (the raised cosine is monotonic in distance, and extension commutes
    # with union), so the expensive whole-object distance transform is done once per mask.
    contexts = {}
    for j, model in enumerate(models, 1):
        k = pairing[j - 1]
        if k not in contexts:
            if multiple:
                contexts.clear()        # each mask serves one shape: free the previous one
            contexts[k] = _MaskContext(session, masks[k], level, keep_soft,
                                       'Mask #%s: ' % masks[k].id_string if multiple else '')
        ctx = contexts[k]
        source = ctx.source
        with_mask = ' with mask #%s' % source.id_string if multiple else ''
        session.logger.status('Focus masks %d/%d: #%s%s' %
                              (j, len(models), model.id_string, with_mask), log=True)
        p_shape = p_combined = None
        if save_masks:
            p_shape, p_combined = _paths(source, model, file_root,
                                          sphere_append, full_append, all_ids)
            if str(p_shape) in written or str(p_combined) in written:
                raise UserError('Output paths collide for #%s' % model.id_string)
            written.update((str(p_shape), str(p_combined)))
        spec = _shape_ellipsoid(model)
        occupied = (_raster_ellipsoid(ctx.raw.shape, ctx.origin, ctx.basis, spec)
                    if spec is not None else _raster_surface(session, source, model))
        if not np.any(occupied):
            raise UserError('Shape #%s has no voxels within mask grid%s' % (model.id_string, with_mask))
        if only_last and j < len(models):
            outputs.append((None, None))
            continue
        sl, local = soften_binary_cropped(occupied, width=width, extend=extend,
                                          voxel_lengths=ctx.voxel_lengths)
        shape_data = np.zeros(ctx.raw.shape, dtype=np.float32)
        if sl is not None:
            shape_data[sl] = local
        shape_volume = _new_volume(session, source, shape_data,
                                   'Focus #%s shape%s' % (model.id_string,
                                                          ' (mask #%s)' % source.id_string if multiple else ''))
        del shape_data
        try:
            if save_masks:
                _save_volume(session, shape_volume, p_shape)
        finally:
            if not keep_models and not keep_one_model and save_masks:
                session.models.close([shape_volume])
        if keep_soft or extend >= 0:
            if ctx.soft_original is None:
                if keep_soft:
                    ctx.soft_original = np.clip(ctx.raw, 0.0, 1.0).astype(np.float32)
                else:
                    ctx.soft_original = soften_binary(ctx.original, width=width, extend=extend,
                                                      voxel_lengths=ctx.voxel_lengths)
            combined_data = ctx.soft_original.copy()
            if sl is not None:
                np.maximum(combined_data[sl], local, out=combined_data[sl])
        else:       # shrinking does not commute with union: do it the long way
            occupied |= ctx.original
            combined_data = soften_binary(occupied, width=width, extend=extend,
                                          voxel_lengths=ctx.voxel_lengths)
        combined_volume = _new_volume(session, source, combined_data,
                                     'Focus #%s plus %s' % (model.id_string,
                                                            'mask #%s' % source.id_string if multiple
                                                            else 'original'))
        del combined_data, occupied
        if save_masks:
            _save_volume(session, combined_volume, p_combined)
        if keep_models or not save_masks and not keep_one_model:
            outputs.append((shape_volume, combined_volume))
        elif keep_one_model:
            if last_kept is not None:
                session.models.close(list(last_kept))
            last_kept = (shape_volume, combined_volume)
            outputs.append(last_kept)
        else:
            session.models.close([combined_volume])
            outputs.append((None, None))
        if save_masks:
            session.logger.info('Saved shape #%s%s: %s ; %s' %
                                (model.id_string, with_mask, p_shape, p_combined))
    session.logger.info('Focus mask create: %d shape(s), %s, %d output files%s' %
                        (len(models), '%d masks paired in order' % len(masks) if multiple else '1 mask',
                         2*len(models) if save_masks else 0,
                         '; one combined volume kept' if keep_one_model else ''))
    return outputs


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, FloatArg, StringArg, BoolArg
    from chimerax.map import MapsArg
    desc = CmdDesc(required=[('mask', MapsArg)],
                   keyword=[('shapes', StringArg), ('level', FloatArg),
                            ('extend', FloatArg), ('width', FloatArg),
                            ('save_masks', BoolArg), ('file_root', StringArg),
                            ('sphere_append', StringArg), ('full_append', StringArg),
                            ('keep_one_model', BoolArg), ('keep_models', BoolArg),
                            ('keep_soft', BoolArg)],
                   required_arguments=['shapes'],
                   synopsis='Create two independent soft masks for each selected focus shape '
                            '(one mask for all shapes, or one mask per shape)')
    register('focus mask create', desc, focus_mask_create, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
