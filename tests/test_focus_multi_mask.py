"""Offline (plain Python, no ChimeraX) checks for several masks in `focus mask create`.
    python tests/test_focus_multi_mask.py

ChimeraX is replaced by tiny stand-ins (fake session, grids and volumes), so this checks the
pairing rules and that every shape is rasterized on, combined with and named after ITS mask."""
import contextlib
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import chimerax_focus_mask_create as F


class UserError(Exception):
    pass


class Grid:
    def __init__(self, values, origin=(0., 0., 0.), step=(1., 1., 1.), cell_angles=(90., 90., 90.),
                 rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), symmetries=None, name=''):
        self.values, self.origin, self.step = np.asarray(values), tuple(origin), tuple(step)
        self.cell_angles, self.rotation, self.symmetries, self.name = cell_angles, rotation, symmetries, name

    def matrix(self):
        return self.values

    def ijk_to_xyz(self, ijk):
        return tuple(o + s * i for o, s, i in zip(self.origin, self.step, ijk))


class Pose:
    def __init__(self, centre=(0., 0., 0.)):
        self.matrix = np.column_stack([np.eye(3), np.asarray(centre, float)])


class Model:
    def __init__(self, *model_id, **attrs):
        self.id, self.id_string = tuple(model_id), '.'.join(map(str, model_id))
        self.scene_position = Pose()
        self.display, self.name = True, 'model'
        self.__dict__.update(attrs)


class Volume(Model):
    pass


class Session:
    def __init__(self, models):
        self._models = list(models)
        self.created = []
        self.logs = []
        outer = self
        self.models = types.SimpleNamespace(list=lambda: list(outer._models),
                                            close=lambda ms: [outer._models.remove(m) for m in ms if m in outer._models])
        self.logger = types.SimpleNamespace(info=self.logs.append, warning=self.logs.append,
                                            status=lambda *a, **k: None)


@contextlib.contextmanager
def fake_chimerax(session, commands):
    def volume_from_grid_data(grid, sess, style=None, show_dialog=False):
        v = Volume(100 + len(session.created), data=grid, name=grid.name)
        session.created.append(v)
        session._models.append(v)
        return v

    mods = {n: types.ModuleType(n) for n in ('chimerax', 'chimerax.core', 'chimerax.core.errors',
                                              'chimerax.core.commands', 'chimerax.core.models',
                                              'chimerax.map', 'chimerax.map_data')}
    mods['chimerax.core.errors'].UserError = UserError
    mods['chimerax.core.commands'].run = lambda sess, text, **k: commands.append(text)
    mods['chimerax.core.models'].Surface = type('Surface', (), {})
    mods['chimerax.map'].volume_from_grid_data = volume_from_grid_data
    mods['chimerax.map_data'].ArrayGridData = Grid
    saved = {n: sys.modules.get(n) for n in mods}
    sys.modules.update(mods)
    try:
        yield
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def make_mask(model_id, blob_xyz, origin, path):
    """40^3 map with a 4-voxel cube of density at blob_xyz (given in world coordinates)."""
    arr = np.zeros((40, 40, 40), np.float32)
    i, j, k = [int(round(c - o)) for c, o in zip(blob_xyz, origin)]
    arr[k:k+4, j:j+4, i:i+4] = 1
    return Volume(*model_id, data=Grid(arr, origin=origin), path=path)


def make_shape(model_id, centre):
    s = Model(*model_id, auto_focus_shape_radii=(3., 3., 3.))
    s.scene_position = Pose(centre)
    return s


def world(volume, xyz):
    """Voxel index (z, y, x) of a world point in a volume's grid."""
    return tuple(int(round(c - o)) for c, o in zip(xyz[::-1], volume.data.origin[::-1]))


def scenario():
    # Three masks on three DIFFERENT grids (offset in x); three shapes, each over its own mask's grid.
    origins = [(0., 0., 0.), (100., 0., 0.), (200., 0., 0.)]
    blobs = [(30., 30., 30.), (130., 30., 30.), (230., 30., 30.)]
    masks = [make_mask((5, k + 1), blobs[k], origins[k], '/data/m%d.mrc' % (k + 1)) for k in range(3)]
    parent = Model(5)
    shape_root = Model(15)
    shapes = [make_shape((15, k + 1), (origins[k][0] + 10, 10., 10.)) for k in range(3)]
    return masks, shapes, [parent, shape_root] + masks + shapes


def check_pairing_rule():
    assert F.plan_mask_pairing(1, 4) == [0, 0, 0, 0]
    assert F.plan_mask_pairing(1, 1) == [0]
    assert F.plan_mask_pairing(3, 3) == [0, 1, 2]
    for n_masks, n_shapes in ((2, 3), (3, 2), (2, 5), (4, 1)):
        try:
            F.plan_mask_pairing(n_masks, n_shapes)
        except ValueError as e:
            assert str(n_masks) in str(e) and str(n_shapes) in str(e)
        else:
            raise AssertionError((n_masks, n_shapes))
    print('pairing rule ok')


def check_count_mismatch_errors_before_any_work():
    masks, shapes, models = scenario()
    session = Session(models)
    with fake_chimerax(session, []):
        for given in (masks[:2], masks[:2] + masks[:1] * 0):
            try:
                F.focus_mask_create(session, given, '#15', level=0.5, width=0)
            except UserError as e:
                text = str(e)
                assert '2 masks and 3 shapes' in text and '#5.1' in text and '#15.3' in text, text
            else:
                raise AssertionError('2 masks vs 3 shapes must be an error')
    assert session.created == [], 'nothing may be built before the count check'
    print('count mismatch errors up front ok')


def check_one_mask_for_all_shapes():
    masks, shapes, models = scenario()
    session = Session(models)
    one = make_mask((7,), (30., 30., 30.), (0., 0., 0.), '/data/one.mrc')
    s2 = [make_shape((16, k + 1), (10. + 8 * k, 10., 10.)) for k in range(3)]
    session._models += [one, Model(16)] + s2
    with fake_chimerax(session, []):
        out = F.focus_mask_create(session, [one], '#16', level=0.5, width=0, keep_models=True)
    assert len(out) == 3 and len(session.created) == 6
    for k, (shape_vol, combined) in enumerate(out):
        a = combined.data.values
        assert a[world(one, (31, 31, 31))] == 1, 'the one mask is in every combined volume'
        assert a[world(one, (10. + 8 * k, 10., 10.))] == 1
        assert shape_vol.data.values[world(one, (31, 31, 31))] == 0
    print('single mask for every shape ok')


def check_masks_paired_in_order():
    masks, shapes, models = scenario()
    session = Session(models)
    with fake_chimerax(session, []):
        # masks passed in scrambled order and as a parent/children mixture: still ID order
        out = F.focus_mask_create(session, [masks[2], masks[0], masks[1]], '#15', level=0.5, width=0,
                                  keep_models=True)
    assert len(out) == 3
    for k, (shape_vol, combined) in enumerate(out):
        mask = masks[k]
        assert shape_vol.data.origin == mask.data.origin, 'output is on its own mask grid'
        s_arr, c_arr = shape_vol.data.values, combined.data.values
        centre = (mask.data.origin[0] + 10, 10., 10.)
        blob = tuple(np.array([30., 30., 30.]) + [mask.data.origin[0], 0, 0])
        assert s_arr[world(mask, centre)] == 1 and s_arr[world(mask, blob)] == 0
        assert c_arr[world(mask, centre)] == 1 and c_arr[world(mask, blob)] == 1, 'shape k + mask k'
        assert 'Focus #15.%d shape' % (k + 1) in shape_vol.name and 'mask #5.%d' % (k + 1) in shape_vol.name
        assert 'mask #5.%d' % (k + 1) in combined.name
    print('masks paired with shapes in ID order ok')


def check_file_names_follow_each_mask():
    masks, shapes, models = scenario()
    session, commands = Session(models), []
    with fake_chimerax(session, commands):
        F.focus_mask_create(session, masks, '#15', level=0.5, width=0, save_masks=True)
    saves = [c.replace('\\', '/').replace('//', '/') for c in commands if c.startswith('save')]
    assert len(saves) == 6, saves
    for k in range(3):
        stem = '/data/m%d_shape_15_%d' % (k + 1, k + 1)
        assert any(stem + '_shape_only.mrc' in c for c in saves), (stem, saves)
        assert any(stem + '_plus_shape.mrc' in c for c in saves)
    # with an explicit fileRoot the shape ID alone keeps the names apart
    masks, shapes, models = scenario()
    session, commands = Session(models), []
    with fake_chimerax(session, commands):
        F.focus_mask_create(session, masks, '#15', level=0.5, width=0, save_masks=True, file_root='/out/x')
    assert len({c for c in commands if c.startswith('save')}) == 6
    print('file names follow each mask ok')


def check_missing_path_message_names_the_mask():
    masks, shapes, models = scenario()
    masks[1].path = None
    session = Session(models)
    with fake_chimerax(session, []):
        try:
            F.focus_mask_create(session, masks, '#15', level=0.5, width=0, save_masks=True)
        except ValueError as e:
            assert '#5.2' in str(e), str(e)
        else:
            raise AssertionError('missing source path must be reported')
    print('missing path message ok')


if __name__ == '__main__':
    check_pairing_rule()
    check_count_mismatch_errors_before_any_work()
    check_one_mask_for_all_shapes()
    check_masks_paired_in_order()
    check_file_names_follow_each_mask()
    check_missing_path_message_names_the_mask()
