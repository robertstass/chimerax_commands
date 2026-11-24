#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Automatic soft mask from a refined map, the recipe of RELION's relion_mask_create and
cryoSPARC's Volume Tools / dynamic masking:

    low-pass filter -> threshold -> extend (dilate) -> raised-cosine soft edge

Load at startup with `open /path/to/chimerax_automask.py` (the repository directory must
be importable so that `chimerax_custom_utils.mask_utils` is found).

    automask #1                                      # 15 A low-pass, 0.2 x max, extend 3 px, soft 12 px
    automask #1 resolution 15 threshold 0.005 extend 3 width 12       # RELION-style absolute level
    automask #1 relativeThreshold 0.2 extend 6 width 12 units angstroms  # cryoSPARC-style
    automask #1 resolution 20 keepLargest true fillHoles true
    automask #1 modelId #10                          # put the mask at #10 (also 10.2 or #10.2)
    automask #1-3                                    # several maps: masks go to submodels #4.1-3
    automask #1-3 modelId #10                        # ... or #10.1, #10.2, #10.3

cryoSPARC near/far (A): extend = near, width = far - near, units angstroms.
RELION: --lowpass, --ini_threshold, --extend_inimask (px), --width_soft_edge (px).
The log reports the absolute threshold used on the low-passed map, so it can be
reproduced in either program.
"""

import numpy as np
from chimerax_custom_utils.mask_utils import (
    automask, grid_voxel_lengths_kji, check_orthogonal_grid)
from chimerax_custom_utils.model_ids import model_id_arg, sorted_inputs, output_ids_for, ensure_parents


def auto_mask(session, volume, resolution=15., threshold=None, relative_threshold=None,
              extend=3., width=12., units='pixels', edge_width=2.0, keep_largest=False,
              fill_holes=False, invert=False, model_id=None):
    """One map gives one mask; several maps give submodels (modelId, or the next free top-level
    number, becomes the parent: #10.1, #10.2, ... in input model-ID order)."""
    from chimerax.core.errors import UserError

    volumes = sorted_inputs(volume, 'automask')
    if threshold is not None and relative_threshold is not None:
        raise UserError('Give either threshold (absolute) or relativeThreshold, not both')
    if not all(np.isfinite(v) for v in (resolution, extend, width, edge_width)) or \
            resolution < 0 or width < 0 or edge_width < 0:
        raise UserError('resolution, width and edgeWidth must be >= 0 and extend finite')
    try:
        for vol in volumes:
            check_orthogonal_grid(vol.data)
    except ValueError as err:
        raise UserError('automask: %s' % err)
    ids = output_ids_for(session, len(volumes), model_id, 'automask')
    outputs = [_automask_volume(session, vol, resolution, threshold, relative_threshold, extend,
                                width, units, edge_width, keep_largest, fill_holes, invert, ids[k])
               for k, vol in enumerate(volumes)]
    if len(outputs) > 1:
        session.logger.info('automask: made %s' % ' '.join('#' + o.id_string for o in outputs))
    return outputs[0] if len(outputs) == 1 else outputs


def _automask_volume(session, vol, resolution, threshold, relative_threshold, extend, width, units,
                     edge_width, keep_largest, fill_holes, invert, model_id):
    from chimerax.core.errors import UserError
    from chimerax.map_data import ArrayGridData
    from chimerax.map import volume_from_grid_data

    grid = vol.data
    try:
        check_orthogonal_grid(grid)
        mask, info = automask(
            grid.matrix(), grid_voxel_lengths_kji(grid), resolution=resolution,
            threshold=threshold,
            relative_threshold=0.2 if relative_threshold is None else relative_threshold,
            extend=extend, width=width, units=units, edge_width=edge_width,
            keep_largest=keep_largest, fill_holes=fill_holes, invert=invert)
    except ValueError as err:
        raise UserError('automask: %s' % err)
    new_grid = ArrayGridData(
        mask, origin=grid.origin, step=grid.step, cell_angles=grid.cell_angles,
        rotation=grid.rotation, symmetries=grid.symmetries,
        name='Automask of %s' % vol.name)
    ensure_parents(session, model_id, 'automask')
    output = volume_from_grid_data(new_grid, session, model_id=model_id)
    output.scene_position = vol.scene_position
    volume_a3 = info['voxels'] * float(np.prod(grid_voxel_lengths_kji(grid)))
    session.logger.info(
        'Automask of %s: low-pass %s; threshold %.4g on the filtered map (max %.4g); binary mask '
        '%d voxels (%.3g A^3, %d component%s); extended %.3g px, soft edge %.3g px (%.3g A / %.3g A)%s.' %
        (vol.name, ('%.3g A' % resolution) if resolution else 'none', info['threshold'],
         info['filtered_max'], info['voxels'], volume_a3, info['components'],
         '' if info['components'] == 1 else 's (largest kept)' if keep_largest else 's',
         info['extend_px'], info['width_px'], info['extend_px'] * info['mean_voxel'],
         info['width_px'] * info['mean_voxel'], '; inverted' if invert else ''))
    relion = ('relion_mask_create --i <map.mrc> --o mask.mrc%s --angpix %.6g --ini_threshold %.6g '
              '--extend_inimask %.6g --width_soft_edge %.6g%s' %
              (' --lowpass %.6g' % resolution if resolution else '', info['mean_voxel'],
               info['threshold'], info['extend_px'], info['width_px'], ' --invert' if invert else ''))
    session.logger.info('Equivalent RELION command%s: %s' % (
        ' (without keepLargest/fillHoles, which RELION has no equivalent for)'
        if keep_largest or fill_holes else '', relion))
    if info['components'] > 1 and not keep_largest:
        session.logger.info('The binary mask has %d disconnected pieces; use keepLargest true '
                            'or a higher threshold to drop noise islands.' % info['components'])
    return output


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, FloatArg, BoolArg, EnumOf
    from chimerax.map import MapsArg

    desc = CmdDesc(
        required=[('volume', MapsArg)],
        keyword=[('resolution', FloatArg), ('threshold', FloatArg),
                 ('relative_threshold', FloatArg), ('extend', FloatArg), ('width', FloatArg),
                 ('units', EnumOf(['pixels', 'angstroms'])), ('edge_width', FloatArg),
                 ('keep_largest', BoolArg), ('fill_holes', BoolArg), ('invert', BoolArg),
                 ('model_id', model_id_arg())],
        synopsis='Make a soft mask from a map: low-pass, threshold, extend, soft edge')
    register('automask', desc, auto_mask, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
