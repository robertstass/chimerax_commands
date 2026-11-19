"""Offline (plain Python, no ChimeraX) checks for chimerax_select_by_name.py and chimerax_color_map.py.
    python tests/test_select_and_color_map.py
Needs matplotlib (shipped with ChimeraX); the color map checks are skipped only if it is not installed."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repo root
sys.path.insert(0, ROOT)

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
    check_color_map()
