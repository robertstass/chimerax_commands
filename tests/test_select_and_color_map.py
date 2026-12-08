"""Offline (plain Python, no ChimeraX) checks for chimerax_select_by_name.py and chimerax_color_map.py.
    python tests/test_select_and_color_map.py
Needs matplotlib (shipped with ChimeraX); the color map checks are skipped only if it is not installed."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repo root
sys.path.insert(0, ROOT)

import chimerax_select_by_name as sbn
from chimerax_custom_utils import spec_chunks
from chimerax_select_by_name import make_matcher, matching_ids, selection_command
import chimerax_color_map as cm


class FakeModel:
    def __init__(self, id_string, name):
        self.id_string, self.name = id_string, name


MODELS = [FakeModel('1', 'J263_map.mrc'), FakeModel('2', 'J263_mask.mrc'), FakeModel('3', 'J264_map.mrc'),
          FakeModel('3.1', 'J263_sub.mrc'), FakeModel('4', 'model.cif'), FakeModel(None, 'J263_x.mrc'),
          FakeModel('5', 'j263_lower.MRC')]


def ids(**kw):
    return matching_ids(MODELS, make_matcher(**kw))


def check_select_by_name():
    assert ids(pattern='J263_*.mrc') == ['1', '2', '3.1']           # whole-name wildcard, unregistered skipped
    assert ids(pattern='*.mrc') == ['1', '2', '3', '3.1']
    assert ids(pattern='J263') == []                                # wildcards are anchored, no implicit substring
    assert ids(pattern='J26?_map.mrc') == ['1', '3']
    assert ids(pattern='*.cif') == ['4']
    assert ids(pattern='J263_*.mrc', case_sensitive=False) == ['1', '2', '3.1', '5']
    assert ids(regex=r'J263_.*\.mrc') == ['1', '2', '3.1']          # the tested one-liner
    assert ids(regex='J263') == ['1', '2', '3.1']                   # regex is a search, not anchored
    assert ids(regex='^J26[34]_map') == ['1', '3']
    for bad in (dict(), dict(pattern='a', regex='b')):
        try:
            make_matcher(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError('need exactly one of pattern/regex: %r' % (bad,))
    try:
        make_matcher(regex='(unclosed')
    except ValueError as error:
        assert 'Invalid regular expression' in str(error)
    else:
        raise AssertionError('bad regex must fail loudly')
    # add / subtract / intersect must reach the select command (plain `select` would replace the selection)
    assert selection_command('', ['1', '3.1']) == 'select #1 | #3.1'
    assert selection_command('add', ['1', '3.1']) == 'select add #1 | #3.1'
    assert selection_command('subtract', ['2']) == 'select subtract #2'
    assert selection_command('intersect', ['2']) == 'select intersect #2'
    assert selection_command('', []) == 'select clear' and selection_command('intersect', []) == 'select clear'
    assert selection_command('add', []) is None and selection_command('subtract', []) is None
    print('select by name ok')


def check_select_by_name_chunking():
    """Long selections are split over several commands (ChimeraX hits a RecursionError on very long ones)."""
    ids_ = [str(i) for i in range(1, 11)]
    assert sbn.selection_commands('', ids_, 4) == ['select #1 | #2 | #3 | #4', 'select add #5 | #6 | #7 | #8',
                                                   'select add #9 | #10']       # replace once, then add
    assert sbn.selection_commands('add', ids_, 4)[1] == 'select add #5 | #6 | #7 | #8'
    assert sbn.selection_commands('subtract', ids_, 4)[2] == 'select subtract #9 | #10'
    assert sbn.selection_commands('', ids_, 10) == [selection_command('', ids_)]   # fits: unchanged single command
    assert sbn.selection_commands('intersect', ids_, 10) == [selection_command('intersect', ids_)]
    assert sbn.selection_commands('', [], 4) == ['select clear'] and sbn.selection_commands('add', [], 4) == []
    try:
        sbn.selection_commands('intersect', ids_, 4)
    except ValueError:
        pass
    else:
        raise AssertionError('chunked intersect would silently give the wrong answer')

    # intersect = subtract what is selected and does not match; submodels follow a matching parent
    drop, kept = sbn.intersect_drop_ids(['1', '3.1'], ['1', '1.5', '2', '3', '3.1', '3.2', '4'])
    assert drop == ['2', '3.2', '4'] and kept == ['3'], (drop, kept)     # 1.5 stays: #1 covers it
    assert sbn.intersect_drop_ids(['1'], []) == ([], [])

    # end to end with a stand-in session that fails like ChimeraX when a command names too many models
    limit = 50
    ran, logs = [], []

    def fake_run(session, command, log=True):
        assert command.count('#') <= limit, 'command too long for ChimeraX: %d models' % command.count('#')
        ran.append(command)
        session.apply(command)

    class FakeLogger:
        def info(self, text): logs.append(('info', text))
        def warning(self, text): logs.append(('warning', text))

    class FakeSession:
        def __init__(self, names, selected):
            self.names, self.selected, self.logger = names, set(selected), FakeLogger()
            self.models = types.SimpleNamespace(
                list=lambda: [FakeModel(i, n) for i, n in self.names.items()])
            self.selection = types.SimpleNamespace(            # session.selection.models()
                models=lambda: [FakeModel(i, self.names[i]) for i in sorted(self.selected, key=sbn._key)])

        def apply(self, command):                            # a tiny `select` that understands "#a | #b"
            words = command.split(' ', 1)[1]
            mode = words.split(' ', 1)[0] if words.split(' ', 1)[0] in ('add', 'subtract') else ''
            spec = words[len(mode):].strip()
            hit = set()
            for term in spec.split(' | '):
                t = term.strip('#')
                hit |= {i for i in self.names if i == t or i.startswith(t + '.')}      # a parent covers its submodels
            self.selected = (hit if not mode else self.selected | hit if mode == 'add' else self.selected - hit)

    core = types.ModuleType('chimerax.core')
    commands = types.ModuleType('chimerax.core.commands')
    errors = types.ModuleType('chimerax.core.errors')
    commands.run = fake_run
    errors.UserError = type('UserError', (Exception,), {})
    saved = {k: sys.modules.get(k) for k in ('chimerax', 'chimerax.core', 'chimerax.core.commands', 'chimerax.core.errors')}
    sys.modules.update({'chimerax': types.ModuleType('chimerax'), 'chimerax.core': core,
                        'chimerax.core.commands': commands, 'chimerax.core.errors': errors})
    old_max = spec_chunks.MAX_MODELS_PER_COMMAND
    spec_chunks.MAX_MODELS_PER_COMMAND = limit
    try:
        n = 237                                              # 1, 3, 5 ... match (odd numbers are "map_*")
        names = {str(i): ('map_%d.mrc' % i if i % 2 else 'other_%d.mrc' % i) for i in range(1, n + 1)}
        names.update({'300': 'group', '300.1': 'map_sub.mrc', '300.2': 'other_sub.mrc'})
        odd = {i for i in names if names[i].startswith('map_')}

        for mode, start, want in (('', {'2'}, odd),
                                  ('add', {'2', '4'}, odd | {'2', '4'}),
                                  ('subtract', set(names), set(names) - odd)):
            ran.clear()
            session = FakeSession(names, start)
            sbn._select(session, mode, 'map_*', None, True)
            assert session.selected == want, (mode, len(session.selected), len(want))
            assert len(ran) > 1, 'should have needed several commands'

        ran.clear(); logs.clear()                            # intersect: only selected models that match survive
        session = FakeSession(names, {'1', '2', '3', '4', '300.1', '300.2', '230'})
        sbn._select(session, 'intersect', 'map_*', None, True)
        assert session.selected == {'1', '3', '300.1'}, session.selected
        assert all(c.startswith('select subtract') for c in ran) and ran
        assert not [l for l in logs if l[0] == 'warning'], logs

        ran.clear(); logs.clear()                            # non-matching parent with a matching submodel
        session = FakeSession(names, {'1', '300', '300.1', '300.2'})
        sbn._select(session, 'intersect', 'map_*', None, True)
        assert session.selected == {'1', '300', '300.1'}, session.selected     # #300 left (see warning), #300.2 dropped
        assert any(l[0] == 'warning' and '#300' in l[1] for l in logs), logs
    finally:
        spec_chunks.MAX_MODELS_PER_COMMAND = old_max
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    print('select by name chunking ok')


def check_color_map():
    try:
        import matplotlib      # noqa: F401
    except ImportError:
        print('color map checks SKIPPED: matplotlib is not installed')
        return
    viridis = cm.parse_init('viridis 5')
    assert viridis[0] == '#440154' and viridis[-1] == '#fde725' and len(viridis) == 5, viridis
    rev = cm.parse_init('viridis_r 5')
    assert rev[0] == viridis[-1] and rev[-1] == viridis[0]          # reversed map runs the other way
    assert cm.parse_init('tab10 10')[:3] == ['#1f77b4', '#ff7f0e', '#2ca02c']
    assert cm.parse_init('tab10 3') == ['#1f77b4', '#ff7f0e', '#2ca02c']      # qualitative maps: first n, not interpolated
    assert len(set(cm.parse_init('Set1 6'))) == 6
    tab = cm.parse_init('tab10 25')                                          # n > map length: repeats from the start
    assert len(tab) == 25 and tab[10] == tab[0] and tab[19] == tab[9] and tab[24] == tab[4]

    # ChimeraX palettes, via a stand-in for the ColormapArg lookup
    known = {'paired-4': ['#a6cee3', '#1f78b4', '#b2df8a', '#33a02c'], 'bluered': ['#0000ff', '#ffffff', '#ff0000'],
             'a:b': ['#111111', '#222222']}
    lookup = known.get
    assert cm.parse_init('paired-4', lookup) == known['paired-4']
    assert cm.parse_init('paired 4', lookup) == known['paired-4']                # name + n -> name-n
    assert cm.parse_init('bluered 5', lookup)[0] == '#0000ff' and len(cm.parse_init('bluered 5', lookup)) == 5
    assert cm.parse_init('bluered 5', lookup)[2] == '#ffffff'                    # resampled evenly along the palette
    assert cm.parse_init('viridis 3', lookup) == cm.parse_init('viridis 3')      # matplotlib wins over palettes
    try:
        cm.parse_init('nosuchpalette 4', lookup)
    except ValueError as error:
        assert 'Unknown' in str(error)
    else:
        raise AssertionError('unknown palette must fail loudly')
    assert len(cm.parse_init('plasma 1')) == 1
    assert cm.parse_init('#FF0000 00ff00, 0000FF') == ['#ff0000', '#00ff00', '#0000ff']
    assert cm.parse_init('red #00ff00') == ['#ff0000', '#00ff00']
    assert cm.parse_init('#ff0000') == ['#ff0000']
    for bad in ('', 'notacmap 4', 'viridis', 'viridis 0', '#ff0000 zzz', '#ff0000 5'):
        try:
            cm.parse_init(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('should have failed: %r' % bad)

    assert cm.split_spec_index('#1') == ('#1', None)
    assert cm.split_spec_index('#1 2') == ('#1', 2)
    assert cm.split_spec_index('sel 12') == ('sel', 12)
    assert cm.split_spec_index('#1/A:5') == ('#1/A:5', None)        # digits inside a spec are not an index
    assert cm.split_spec_index('#1/A | #2/B 3') == ('#1/A | #2/B', 3)

    colors = ['#aa0000', '#00aa00', '#0000aa']
    nxt, seen = 0, []
    for _ in range(5):                                              # next-in-sequence wraps round
        c, nxt = cm.pick(colors, nxt)
        seen.append(c)
    assert seen == colors + colors[:2]
    c, nxt = cm.pick(colors, 0, 3)                                  # 1-based explicit index
    assert c == colors[2] and nxt == 0
    c, nxt = cm.pick(colors, 0, 1)
    assert c == colors[0] and nxt == 1                              # sequence continues after an explicit index
    for bad in (0, 4):
        try:
            cm.pick(colors, 0, bad)
        except ValueError as error:
            assert 'out of range' in str(error)
        else:
            raise AssertionError('index %d must be rejected' % bad)
    print('color map ok')


if __name__ == '__main__':
    check_select_by_name()
    check_select_by_name_chunking()
    check_color_map()
