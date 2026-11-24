"""Offline (plain Python, no ChimeraX) checks for several input maps and the modelId keyword of
automask, lowpass and soft edge mask (shared code: chimerax_custom_utils/model_ids.py).
    python tests/test_model_id_option.py
ChimeraX is replaced by tiny stand-ins (fake session, grid and volume)."""
import contextlib
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from chimerax_custom_utils import model_ids
import chimerax_automask
import chimerax_low_pass
import chimerax_soft_edge_mask


class UserError(Exception):
    pass


class Grid:
    def __init__(self, values, origin=(0., 0., 0.), step=(1., 1., 1.), cell_angles=(90., 90., 90.),
                 rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)), symmetries=None, name=''):
        self.values, self.origin, self.step = np.asarray(values), origin, step
        self.cell_angles, self.rotation, self.symmetries, self.name = cell_angles, rotation, symmetries, name

    def matrix(self):
        return self.values

    def ijk_to_xyz(self, ijk):
        return tuple(o + st * i for o, st, i in zip(self.origin, self.step, ijk))


class Model:
    def __init__(self, *model_id, **attrs):
        self.id = tuple(model_id) or None
        self.scene_position = object()
        self.name = 'map'
        self.__dict__.update(attrs)


Model.id_string = property(lambda self: '.'.join(map(str, self.id)) if self.id else '')


class NoParentError(Exception):
    pass


class Container(Model):
    """Stand-in for chimerax.core.models.Model(name, session): an empty parent."""
    def __init__(self, name, session):
        super().__init__()
        self.name = name


def make_session(ids):
    models = [Model(*i) for i in ids]
    quiet = lambda *a, **k: None
    return types.SimpleNamespace(models=types.SimpleNamespace(list=lambda: models, add=models.extend),
                                 logger=types.SimpleNamespace(info=quiet, warning=quiet, status=quiet))


@contextlib.contextmanager
def fake_chimerax(created, names=None):
    names = [] if names is None else names
    mods = {n: types.ModuleType(n) for n in ('chimerax', 'chimerax.core', 'chimerax.core.errors',
                                              'chimerax.core.models', 'chimerax.map', 'chimerax.map_data')}
    mods['chimerax.core.errors'].UserError = UserError
    mods['chimerax.core.models'].Model = Container
    mods['chimerax.map_data'].ArrayGridData = Grid

    def volume_from_grid_data(grid, session, model_id=None, **kw):
        have = {tuple(m.id) for m in session.models.list() if m.id}
        if model_id and len(model_id) > 1 and tuple(model_id[:-1]) not in have:      # ChimeraX's rule
            raise NoParentError('Tried to add model #%s but parent #%s does not exist'
                                % ('.'.join(map(str, model_id)), '.'.join(map(str, model_id[:-1]))))
        created.append(model_id)
        names.append(grid.name)
        volume = Model(*(model_id or (99,)), data=grid)
        session.models.add([volume])
        return volume
    mods['chimerax.map'].volume_from_grid_data = volume_from_grid_data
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


def blob_map(*model_id, name='map'):
    data = np.zeros((20, 20, 20), np.float32)
    data[6:14, 6:14, 6:14] = 1
    return Model(*(model_id or (1,)), data=Grid(data), name=name)


def automask(session, maps, **k):
    return chimerax_automask.auto_mask(session, maps, resolution=0, relative_threshold=0.5, extend=0, width=0, **k)


def lowpass(session, maps, **k):
    return chimerax_low_pass.lowpass(session, maps, resolution=4., **k)


def soft_edge(session, maps, **k):
    return chimerax_soft_edge_mask.soft_edge_mask(session, maps, level=0.5, width=0, **k)


COMMANDS = (('automask', automask), ('lowpass', lowpass), ('soft edge mask', soft_edge))


def check_parse():
    p = model_ids.parse_model_id
    assert p('10') == (10,) and p('#10') == (10,) and p(' #10.2 ') == (10, 2) and p('3.1.4') == (3, 1, 4)
    for bad in ('', '#', 'x', '10.', '1..2', '0', '#0.1', '-3', '1,2', '10 20'):
        try:
            p(bad)
        except ValueError:
            continue
        raise AssertionError(repr(bad))
    assert model_ids.id_text((10, 2)) == '#10.2'
    print('model id parsing ok')


def check_output_goes_to_requested_id():
    for name, run in COMMANDS:
        created = []
        with fake_chimerax(created):
            session = make_session([(1,)])
            out = run(session, [blob_map()], model_id=(10,))
            out = out[0] if isinstance(out, list) else out
            assert created == [(10,)] and out.id == (10,), name
            run(session, [blob_map()], model_id=(10, 2))
            assert created[-1] == (10, 2), name
            run(session, [blob_map()])
            assert created[-1] is None, '%s: without modelId ChimeraX picks the number, as before' % name
    print('output id ok for automask, lowpass, soft edge mask')


def check_id_in_use_is_refused_before_any_work():
    for name, run in COMMANDS:
        created = []
        with fake_chimerax(created):
            session = make_session([(1,), (10,), (10, 3)])
            for taken in ((10,), (10, 3), (1,)):
                try:
                    run(session, [blob_map()], model_id=taken)
                except UserError as e:
                    assert '%s: model #%s already exists' % (name, '.'.join(map(str, taken))) in str(e), str(e)
                else:
                    raise AssertionError((name, taken))
            assert created == [], name
            run(session, [blob_map()], model_id=(10, 4))        # a free submodel slot is fine
            assert created == [(10, 4)], name
    print('id in use refused ok')


def check_planning():
    p = model_ids.plan_output_ids
    assert p(1, None, set()) == [None] and p(1, (10,), set()) == [(10,)] and p(1, (10, 2), set()) == [(10, 2)]
    assert p(3, (10,), set()) == [(10, 1), (10, 2), (10, 3)]
    assert p(2, (10, 2), set()) == [(10, 2, 1), (10, 2, 2)]
    assert p(3, None, {(1,), (2,)}) == [(3, 1), (3, 2), (3, 3)]
    assert p(2, None, {(1,), (3,)}) == [(2, 1), (2, 2)], 'lowest unused top-level number, like ChimeraX'
    assert p(2, None, set()) == [(1, 1), (1, 2)]
    print('output id planning ok')


def check_several_maps_make_submodels():
    for name, run in COMMANDS:
        created, names = [], []
        with fake_chimerax(created, names):
            session = make_session([(1,), (2,), (3,)])
            maps = [blob_map(3, name='c'), blob_map(1, name='a'), blob_map(2, name='b')]   # any order
            out = run(session, maps)
            assert created == [(4, 1), (4, 2), (4, 3)], (name, created)
            assert [(n.split()) for n in names][0].count('a') and 'b' in names[1].split() and 'c' in names[2].split(), (name, names)
            assert [o.id for o in out] == created, name
            created.clear()
            run(session, maps, model_id=(10,))
            assert created == [(10, 1), (10, 2), (10, 3)], (name, created)
            created.clear()
            run(session, maps[:2], model_id=(10, 2))
            assert created == [(10, 2, 1), (10, 2, 2)], (name, created)
            created.clear()
            run(session, maps[:1])
            assert created == [None], '%s: one map is still one model, placed by ChimeraX' % name
    print('several maps give submodels ok')


def containers(session):
    return [m for m in session.models.list() if isinstance(m, Container)]


def check_missing_parents_are_created():
    for name, run in COMMANDS:
        created = []
        with fake_chimerax(created):
            maps = lambda: [blob_map(1), blob_map(2)]
            # default: parent #3 does not exist, so it is made (once), then #3.1 and #3.2
            session = make_session([(1,), (2,)])
            run(session, maps())
            assert created == [(3, 1), (3, 2)], (name, created)
            parents = containers(session)
            assert [p.id for p in parents] == [(3,)] and name in parents[0].name.lower(), (name, parents)
            # modelId #10 that does not exist yet
            created.clear()
            session = make_session([(1,), (2,)])
            run(session, maps(), model_id=(10,))
            assert created == [(10, 1), (10, 2)] and [p.id for p in containers(session)] == [(10,)], name
            # an existing #10 is used as it is, not replaced or duplicated
            created.clear()
            session = make_session([(1,), (2,), (10,)])
            run(session, maps(), model_id=(10,))
            assert created == [(10, 1), (10, 2)] and containers(session) == [], name
            # deeper: both #10 and #10.2 are missing, made shortest first
            created.clear()
            session = make_session([(1,), (2,)])
            run(session, maps(), model_id=(10, 2))
            assert created == [(10, 2, 1), (10, 2, 2)], (name, created)
            assert [p.id for p in containers(session)] == [(10,), (10, 2)], name
            # one map with a submodel ID needs the parent too; a plain top-level ID needs none
            created.clear()
            session = make_session([(1,)])
            run(session, [blob_map(1)], model_id=(7, 3))
            assert created == [(7, 3)] and [p.id for p in containers(session)] == [(7,)], name
            created.clear()
            session = make_session([(1,)])
            run(session, [blob_map(1)], model_id=(7,))
            assert created == [(7,)] and containers(session) == [], name
            # a second run into the same default place finds #3 taken and uses the next number
            session = make_session([(1,), (2,)])
            run(session, maps())
            created.clear()
            run(session, maps())
            assert created == [(4, 1), (4, 2)], (name, created)
    print('missing parents created ok')


def check_outputs_follow_input_order():
    for name, run in COMMANDS:
        created, names = [], []
        with fake_chimerax(created, names):
            session = make_session([(1,), (2,)])
            run(session, [blob_map(2, name='second'), blob_map(1, name='first')], model_id=(10,))
            assert 'first' in names[0] and 'second' in names[1], (name, names)
    print('outputs follow input model-ID order ok')


def check_conflicts_refused_before_any_work():
    for name, run in COMMANDS:
        created = []
        with fake_chimerax(created):
            session = make_session([(1,), (2,), (10,), (10, 2)])
            maps = [blob_map(1), blob_map(2)]
            try:
                run(session, maps, model_id=(10,))                  # #10.2 is taken
            except UserError as e:
                assert '%s: model #10.2 already exists' % name in str(e), str(e)
            else:
                raise AssertionError(name)
            assert created == [], 'nothing may be made when any target ID is taken'
    print('conflicts refused before any work ok')


def check_bad_grid_stops_everything():
    for name, run in (('automask', automask), ('lowpass', lowpass)):
        created = []
        with fake_chimerax(created):
            session = make_session([(1,), (2,)])
            tilted = blob_map(2)
            tilted.data.cell_angles = (90., 90., 60.)
            try:
                run(session, [blob_map(1), tilted])
            except UserError:
                pass
            else:
                raise AssertionError('%s: a non-orthogonal grid must be refused' % name)
            assert created == [], '%s: no output may be made when a later map is unusable' % name
    print('bad grid refused up front ok')


if __name__ == '__main__':
    check_parse()
    check_output_goes_to_requested_id()
    check_id_in_use_is_refused_before_any_work()
    check_planning()
    check_several_maps_make_submodels()
    check_missing_parents_are_created()
    check_outputs_follow_input_order()
    check_conflicts_refused_before_any_work()
    check_bad_grid_stops_everything()
