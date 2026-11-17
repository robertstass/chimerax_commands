#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Load at startup with `open /path/to/chimerax_soft_edge_mask.py`.
The repository directory must be importable so that
`chimerax_custom_utils.mask_utils` can be found.
"""

import numpy as np
from chimerax_custom_utils.mask_utils import soften_binary, grid_voxel_lengths_kji, soft_input_note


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


def soft_edge_mask(session, mask, level=0.95, extend=0., width=12.):
    from chimerax.core.errors import UserError
    from chimerax.map_data import ArrayGridData
    from chimerax.map import volume_from_grid_data

    volume = mask[0] if isinstance(mask, (list, tuple)) else mask
    if volume is None:
        raise UserError('Please specify a mask volume')
    if not (np.isfinite(level) and np.isfinite(extend) and np.isfinite(width)
            and width >= 0):
        raise UserError('level and extend must be finite; width must be >= 0')

    grid = volume.data
    note = soft_input_note(grid.matrix(), level)
    if note:
        session.logger.warning(note)
    session.logger.status('Binarizing map at threshold %.3g...' % level, log=True)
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
    output = volume_from_grid_data(new_grid, session)
    output.scene_position = volume.scene_position
    return output


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, FloatArg
    from chimerax.map import MapsArg

    desc = CmdDesc(
        required=[('mask', MapsArg)],
        keyword=[('extend', FloatArg), ('level', FloatArg), ('width', FloatArg)],
        synopsis='Threshold a mask, extend/shrink, and apply a raised-cosine soft edge.')
    register('soft edge mask', desc, soft_edge_mask, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
