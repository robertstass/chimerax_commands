#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Fourier low-pass filter (ChimeraX only has a Gaussian filter, `volume gaussian`).

In ChimeraX, load at startup with `open /path/to/chimerax_low_pass.py` (the repository
directory must be importable so that `chimerax_custom_utils.mask_utils` is found):

    lowpass #1 resolution 15
    lowpass #1,2 resolution 8 edgeWidth 4
    lowpass #1 resolution 20 type gaussian
    lowpass #1 resolution 15 modelId #10      # put the result at #10
    lowpass #1-3 resolution 15                # several maps: results go to submodels #4.1-3
    lowpass #1-3 resolution 15 modelId #10    # ... or #10.1, #10.2, #10.3

Outside ChimeraX (needs `pip install mrcfile numpy scipy`):

    python chimerax_low_pass.py in.mrc out.mrc --resolution 15
    python chimerax_low_pass.py in.mrc out.mrc -r 15 --edge-width 4 --angpix 1.1

The default 'cosine' filter passes everything below the cutoff, removes everything above
it and has a raised-cosine edge centred on 1/resolution, `edgeWidth` Fourier pixels wide
(`type relion` reproduces RELION's lowPassFilterMap exactly for cubic maps: the cutoff is
rounded to a whole Fourier shell).  'gaussian' is 0.5 at the cutoff.  Existing output files are
overwritten.
"""

import sys

import numpy as np
from chimerax_custom_utils.mask_utils import (
    low_pass_filter, grid_voxel_lengths_kji, check_orthogonal_grid)
from chimerax_custom_utils.model_ids import model_id_arg, sorted_inputs, output_ids_for, ensure_parents


def lowpass(session, volumes, resolution, edge_width=2.0, type='cosine', model_id=None):
    from chimerax.core.errors import UserError
    from chimerax.map_data import ArrayGridData
    from chimerax.map import volume_from_grid_data

    volumes = sorted_inputs(volumes, 'lowpass')
    try:
        for volume in volumes:
            check_orthogonal_grid(volume.data)
    except ValueError as err:
        raise UserError('lowpass: %s' % err)
    ids = output_ids_for(session, len(volumes), model_id, 'lowpass')
    outputs = []
    for k, volume in enumerate(volumes):
        grid = volume.data
        try:
            check_orthogonal_grid(grid)
            session.logger.status('Low-pass filtering %s at %.3g A...' % (volume.name, resolution),
                                  log=True)
            filtered = low_pass_filter(grid.matrix(), grid_voxel_lengths_kji(grid), resolution,
                                       edge_width=edge_width, kind=type)
        except ValueError as err:
            raise UserError('lowpass: %s' % err)
        new_grid = ArrayGridData(
            filtered, origin=grid.origin, step=grid.step,
            cell_angles=grid.cell_angles, rotation=grid.rotation,
            symmetries=grid.symmetries,
            name='%s low pass %.3g A' % (volume.name, resolution))
        ensure_parents(session, ids[k], 'lowpass')
        output = volume_from_grid_data(new_grid, session, model_id=ids[k])
        output.scene_position = volume.scene_position
        outputs.append(output)
    if len(outputs) > 1:
        session.logger.info('lowpass: made %s' % ' '.join('#' + o.id_string for o in outputs))
    return outputs[0] if len(outputs) == 1 else outputs


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, FloatArg, EnumOf
    from chimerax.map import MapsArg

    desc = CmdDesc(
        required=[('volumes', MapsArg)],
        keyword=[('resolution', FloatArg), ('edge_width', FloatArg),
                 ('type', EnumOf(['cosine', 'relion', 'gaussian'])), ('model_id', model_id_arg())],
        required_arguments=['resolution'],
        synopsis='Fourier low-pass filter a map at a resolution in Angstroms')
    register('lowpass', desc, lowpass, logger=logger)


# ---------------------------------------------------------------------------
# Standalone command line
# ---------------------------------------------------------------------------

def read_mrc(path, angpix=None):
    """(data k,j,i float32, voxel lengths in A as (k,j,i), mrcfile header)."""
    try:
        import mrcfile
    except ImportError:
        raise SystemExit('The standalone command line needs the mrcfile package: pip install mrcfile')
    with mrcfile.open(path, permissive=True) as mrc:
        data = np.array(mrc.data, dtype=np.float32)
        vs = mrc.voxel_size
        lengths = (float(vs.z), float(vs.y), float(vs.x))
        origin = (float(mrc.header.origin.x), float(mrc.header.origin.y), float(mrc.header.origin.z))
        starts = (int(mrc.header.nxstart), int(mrc.header.nystart), int(mrc.header.nzstart))
    if data.ndim != 3:
        raise SystemExit('%s is not a 3D map (shape %s)' % (path, data.shape))
    if angpix is not None:
        lengths = (angpix,) * 3
    if min(lengths) <= 0:
        raise SystemExit('%s has no voxel size in its header: give it with --angpix' % path)
    return data, lengths, dict(origin=origin, starts=starts)


def write_mrc(path, data, lengths, header):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        mrc.voxel_size = (lengths[2], lengths[1], lengths[0])
        mrc.header.origin = header['origin']
        mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = header['starts']
        mrc.update_header_stats()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Fourier low-pass filter an MRC map.')
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('-r', '--resolution', type=float, required=True, help='cutoff in Angstroms')
    parser.add_argument('--edge-width', type=float, default=2.0,
                        help='cosine edge width in Fourier pixels (default 2; 0 = brick wall)')
    parser.add_argument('--type', choices=('cosine', 'relion', 'gaussian'), default='cosine')
    parser.add_argument('--angpix', type=float, default=None,
                        help='voxel size in A if missing/wrong in the input header')
    args = parser.parse_args(argv)
    data, lengths, header = read_mrc(args.input, args.angpix)
    try:
        filtered = low_pass_filter(data, lengths, args.resolution, args.edge_width, args.type)
    except ValueError as err:
        raise SystemExit('lowpass: %s' % err)
    write_mrc(args.output, filtered, lengths, header)
    print('Wrote %s (%s filter at %.3g A, voxel size %.4g A)' %
          (args.output, args.type, args.resolution, float(np.mean(lengths))))


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
elif __name__ == '__main__':
    main()
