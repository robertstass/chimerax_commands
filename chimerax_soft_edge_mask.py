#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
    soft edge mask #1 level 0.5 extend 2 width 12 modelId #10     # modelId: put the result at #10
    soft edge mask #1-3 width 12            # several masks: results go to submodels #4.1-3
    soft edge mask #1-3 width 12 modelId #10    # ... or #10.1, #10.2, #10.3

Load at startup with `open /path/to/chimerax_soft_edge_mask.py`.
The repository directory must be importable so that
`chimerax_custom_utils.mask_utils` can be found.
"""

import numpy as np
from chimerax_custom_utils.mask_utils import soften_binary, grid_voxel_lengths_kji, soft_input_note
from chimerax_custom_utils.model_ids import model_id_arg, sorted_inputs, output_ids_for, ensure_parents


def extend_and_soften_mask(img_in, ini_threshold, extend_ini_mask,
                           width_soft_mask_edge, voxel_lengths=(1., 1., 1.)):
    """Backward-compatible wrapper around the shared utility.

    `img_in` is a density array in (k, j, i) order.  Voxel lengths are also
    given in (k, j, i) order.  `width` and `extend` are in mean-voxel units.
    """
    binary = np.asarray(img_in) >= ini_threshold
    # strict=True is RELION's convention (relion_mask_create / autoMask): a voxel is
    # added/removed only if its distance is strictly less than the extend distance.
    return soften_binary(binary, width=width_soft_mask_edge,
                         extend=extend_ini_mask, voxel_lengths=voxel_lengths,
                         strict=True)


_voxel_lengths_kji = grid_voxel_lengths_kji     # kept for backward compatibility


def soft_edge_mask(session, mask, level=0.95, extend=0., width=12., model_id=None):
    """One mask gives one result; several give submodels (modelId, or the next free top-level
    number, becomes the parent: #10.1, #10.2, ... in input model-ID order)."""
    from chimerax.core.errors import UserError

    volumes = sorted_inputs(mask, 'soft edge mask')
    if not (np.isfinite(level) and np.isfinite(extend) and np.isfinite(width)
            and width >= 0):
        raise UserError('level and extend must be finite; width must be >= 0')
    ids = output_ids_for(session, len(volumes), model_id, 'soft edge mask')
    outputs = [_soft_edge_volume(session, volume, level, extend, width, ids[k])
               for k, volume in enumerate(volumes)]
    if len(outputs) > 1:
        session.logger.info('soft edge mask: made %s' % ' '.join('#' + o.id_string for o in outputs))
    return outputs[0] if len(outputs) == 1 else outputs


def _soft_edge_volume(session, volume, level, extend, width, model_id):
    from chimerax.map_data import ArrayGridData
    from chimerax.map import volume_from_grid_data

    grid = volume.data
    note = soft_input_note(grid.matrix(), level)
    if note:
        session.logger.warning(note)
    session.logger.status('Binarizing %s at threshold %.3g...' % (volume.name, level), log=True)
    if extend:
        session.logger.status('%s mask by %.3g px...' %
                              ('Extending' if extend > 0 else 'Shrinking', abs(extend)),
                              log=True)
    if width:
        session.logger.status('Adding raised-cosine edge of %.3g px...' % width,
                              log=True)

    softened = extend_and_soften_mask(
        grid.matrix(), level, extend, width,
        voxel_lengths=_voxel_lengths_kji(grid))
    new_grid = ArrayGridData(
        softened, origin=grid.origin, step=grid.step,
        cell_angles=grid.cell_angles, rotation=grid.rotation,
        symmetries=grid.symmetries,
        name='Soft edge mask of %s' % volume.name)
    ensure_parents(session, model_id, 'soft edge mask')
    output = volume_from_grid_data(new_grid, session, model_id=model_id)
    output.scene_position = volume.scene_position
    return output


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, FloatArg
    from chimerax.map import MapsArg

    desc = CmdDesc(
        required=[('mask', MapsArg)],
        keyword=[('extend', FloatArg), ('level', FloatArg), ('width', FloatArg),
                 ('model_id', model_id_arg())],
        synopsis='Threshold a mask, extend/shrink, and apply a raised-cosine soft edge.')
    register('soft edge mask', desc, soft_edge_mask, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
