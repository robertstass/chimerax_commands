"""Offline (plain Python, no ChimeraX) checks for chimerax_for_each.py.
    python tests/test_for_each.py"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chimerax_for_each as fe


def fake_resolve(spec, submodels=False):
    """'#1-5', '#5.1-3', '#1,3,7' -> [(id_tuple, name)] (a stand-in for ChimeraX's model specs)."""
    ids = []
    for part in spec.lstrip('#').split(','):
        m = re.fullmatch(r'(\d+(?:\.\d+)*?)(?:\.(\d+))?(?:-(\d+))?', part)
        head = tuple(int(x) for x in m.group(1).split('.'))
        if m.group(2) is not None or m.group(3) is not None:
            if m.group(2) is not None:
                head, lo = head, int(m.group(2))
            else:
                head, lo = head[:-1], head[-1]
            hi = int(m.group(3)) if m.group(3) else lo
            ids += [head + (k,) for k in range(lo, hi + 1)]
        else:
            ids.append(head)
    ids = fe.topmost_ids(ids)
    if submodels:
        ids = [i + (k,) for i in ids for k in (1, 2)]
    return [(i, 'model%s' % fe.id_string(i)) for i in ids]


def build(text, delimiter=',', submodels=False):
    return fe.build_variables(text, fake_resolve, delimiter, submodels)


class Session:
    def __init__(self, ids):
        self.ids = set(ids)


def loop(sources, template, existing=(), fail_on=(), stop=True):
    """Run against a fake session whose 'commands' register the id after 'modelId #'."""
    s, seen = Session(existing), []

    def runner(cmd):
        seen.append(cmd)
        if len(seen) in fail_on:
            raise RuntimeError('boom %d' % len(seen))
        if 'modelId #' in cmd:
            s.ids.add(tuple(int(x) for x in cmd.split('modelId #')[1].split()[0].rstrip(';').split('.')))
    out = fe.run_loop(build(sources), template, lambda: list(s.ids), runner, lambda t: None, stop_on_error=stop)
    return out + (s,)


def raises(fn, text=''):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError('expected ValueError containing %r' % text)


def commands(sources, template, existing=()):
    return loop(sources, template, existing)[0]


def check_command_start():
    f = fe.find_command_start
    for text, opener in (('#1-5 "cmd #$"', '"cmd'), ('m in #1-5, a in 0:90:15 "x"', '"x"'),
                         ('p in "0,0,5","10,0,5" "run #$"', '"run'),       # quotes after `in` / comma are items
                         ("c in 'a b', \"c d\" 'go'", "'go'")):
        assert f(text) == text.rindex(opener), (text, f(text))
    raises(lambda: f('#1-5 cmd'), 'in quotes')
    raises(lambda: f('"cmd"'), 'before')
    raises(lambda: f('p in "oops'), 'Unterminated')
    print('command start ok')


def check_split_sources():
    s = fe.split_sources
    assert s('#1-5') == [(None, '#1-5')]
    assert s('m in #1-5, a in 0:90:15') == [('m', '#1-5'), ('a', '0:90:15')]
    assert s('c in red, green, blue') == [('c', 'red,green,blue')]           # forgiving spaces
    assert s('c in red, green, n in 1:3') == [('c', 'red,green'), ('n', '1:3')]
    assert s('p in "0,0,5","10, 0, 5", q in 1,2') == [('p', '"0,0,5","10, 0, 5"'), ('q', '1,2')]
    assert s('#1,3,5-7') == [(None, '#1,3,5-7')]                              # model-spec commas
    raises(lambda: s('#1-5, a in 1:3'), 'mix')
    raises(lambda: s(''), 'No loop')
    print('split sources ok')


def check_ranges():
    r = fe.expand_range
    assert r('0:90:15') == [0, 15, 30, 45, 60, 75, 90] and all(isinstance(x, int) for x in r('0:90:15'))
    assert r('1:4') == [1, 2, 3, 4] and r('4:1') == [4, 3, 2, 1]
    assert r('90:0:-30') == [90, 60, 30, 0]
    assert r('0:1:0.25') == [0, 0.25, 0.5, 0.75, 1.0]
    assert [fe._render(x) for x in r('0:1:0.1')][-3:] == ['0.8', '0.9', '1'], 'no float drift'
    assert len(r('0:1:0.1')) == 11
    assert r('0:90:n=7') == [0, 15, 30, 45, 60, 75, 90] and r('5:9:n=1') == [5]
    assert r('-1:1:0.5') == [-1, -0.5, 0.0, 0.5, 1.0]
    assert r('5:5') == [5]
    raises(lambda: r('0:10:0'), 'cannot be 0')
    raises(lambda: r('0:10:-1'), 'never reaches')
    raises(lambda: r('0:1e9'), 'Bad range')
    raises(lambda: r('0:1000000:1'), 'too many')
    raises(lambda: r('0:9:n=0'), 'at least 1')
    print('ranges ok')


def check_lists():
    l = fe.split_list
    assert l('red,green,blue') == ['red', 'green', 'blue']
    assert l('red, green ,blue') == ['red', 'green', 'blue']
    assert l('"0,0,5","10,0,5"') == ['0,0,5', '10,0,5']
    assert l("'a b', c") == ['a b', 'c']
    assert l('0,0,5|10,0,5', '|') == ['0,0,5', '10,0,5']
    assert l('a;;b', ';;') == ['a', 'b']
    assert l('one') == ['one']
    raises(lambda: l('a,,b'), 'Empty item')
    raises(lambda: l('a,'), 'Empty item')
    raises(lambda: l('a', ''), 'delimiter')
    print('lists ok')


def check_lockstep():
    v = build('m in #1-3, a in 10:30:10, c in red,green,blue')
    assert fe.iteration_count(v) == 3 and [x.kind for x in v] == ['model', 'range', 'list']
    v = build('m in #1-3, r in 5')                          # one value is used every time
    assert fe.iteration_count(v) == 3 and v[1].value(2) == '5'
    v = build('a in 1:3, c in x')
    assert fe.iteration_count(v) == 3
    raises(lambda: build('m in #1-5, a in 0:90:15'), 'm has 5, a has 7')
    raises(lambda: build('a in 1:3, c in x,y'), 'a has 3, c has 2')
    raises(lambda: build('a in 1:3, a in 4:6'), 'twice')
    raises(lambda: build('i in 1:3'), 'reserved')
    print('lockstep ok')


def check_zip_mode():
    notes = []
    zb = lambda text, **k: fe.build_variables(text, fake_resolve, zip_mode=True, warn=notes.append, **k)
    v = zb('m in #1-5, a in 0:90:15')                       # 5 models, 7 angles
    assert fe.iteration_count(v) == 3 + 2 and [len(x.values) for x in v] == [5, 5]
    assert v[1].values == [0, 15, 30, 45, 60]
    assert len(notes) == 1 and 'first 5' in notes[0] and 'a: 2 of 7 values unused (75, 90)' in notes[0], notes
    notes.clear()
    v = zb('a in 1:10, c in x,y,z, m in #1-4')              # three sources, shortest wins
    assert fe.iteration_count(v) == 3 and [len(x.values) for x in v] == [3, 3, 3]
    assert 'a: 7 of 10' in notes[0] and 'm: 1 of 4 values unused (#4)' in notes[0], notes
    notes.clear()
    v = zb('a in 1:20, c in x')                             # a single value still broadcasts
    assert fe.iteration_count(v) == 20 and v[1].value(19) == 'x' and not notes
    notes.clear()
    zb('a in 1:4, c in w,x,y,z')                            # equal lengths: no warning
    zb('a in 1:3')
    assert notes == []
    notes.clear()
    zb('a in 0:50, c in x,y')
    assert 'a: 49 of 51 values unused (2, 3, 4, 5, 6, 7 ...)' in notes[0], notes
    # strict mode is unchanged, and now points at the option
    raises(lambda: build('m in #1-5, a in 0:90:15'), 'zip true')
    # a zipped loop runs the shortened commands
    c = fe.run_loop(zb('m in #1-3, a in 0:90:30'), 'x #$ ${a}', lambda: [], None, lambda t: None)[0]
    assert c == ['x #1 0', 'x #2 30', 'x #3 60']
    print('zip mode ok')


def check_placeholders():
    cmd = lambda src, t, i=1, **k: commands(src, t)[i - 1]
    m = 'm in #3-5'
    assert cmd(m, 'shape coordinateSystem #$') == 'shape coordinateSystem #3'
    assert cmd(m, 'x #$', i=3) == 'x #5'
    assert cmd('#5.1-3', 'close #$.1-2', i=2) == 'close #5.2.1-2'
    assert cmd(m, 'a ${m} ${id} ${m.name} ${name}', i=2) == 'a 4 4 model4 model4'
    assert cmd('#5.1-3', 'open f${id}.mrc', i=3) == 'open f5.3.mrc'
    assert cmd('a in 0:90:45', 'turn y ${a}', i=3) == 'turn y 90'
    assert cmd('a in 0:1:0.25', 'v ${a*2+1} ${a:.2f} ${a/4}', i=2) == 'v 1.5 0.25 0.0625'
    assert cmd('a in 1:3', 'f${i:03d} ${a:03d} ${n} ${n-1} ${i+10}', i=2) == 'f002 002 3 2 12'
    assert cmd('a in 0:0.3:0.1', 'x ${a}', i=4) == 'x 0.3'
    assert cmd('c in red,green', 'color #1 ${c}; save ${c}.png', i=2) == 'color #1 green; save green.png'
    assert cmd('s in 2,4,8', 'v ${s*2} ${s:d}', i=3) == 'v 16 8'            # list items work as numbers
    assert cmd('a in 1:2', 'v ${(a+1)*3} ${-a}', i=2) == 'v 9 -2'
    assert cmd('a in 1:2', 'v ${a:>4}|', i=1) == 'v    1|'
    assert cmd('m in #3-4, a in 10:20:10', 'sphere #$ r ${a} modelId #${i+10}', i=2) == 'sphere #4 r 20 modelId #12'
    assert cmd('#1-2', 'select #1-3 & protein; color #$ #ff00ff') == 'select #1-3 & protein; color #1 #ff00ff'
    assert cmd('c in x', 'n ${c}', i=1) == 'n x'
    # inserted text is never expanded again
    v = [fe.Variable('c', 'list', ['#$ ${i}'])]
    assert fe.expand_command('n ${c}', 1, 1, v, fe.OutputAllocator(lambda: [])) == 'n #$ ${i}'
    print('placeholders ok')


def check_placeholder_errors():          # all found before the first command would run
    bad = [('a in 1:3', '${bogus}', 'Unknown variable'), ('a in 1:3', 'x #$', 'needs a model source'),
           ('m in #1-3', '${m*2}', 'cannot be used in arithmetic'), ('c in a,b', '${c+1}', 'not a number'),
           ('a in 1:3', '${a**2}', 'Only numbers'), ('a in 1:3', '${a:zz}', 'Bad format'),
           ('a in 1:3', '${a.name}', 'not a model'), ('a in 1:3', '${a/0}', 'Division by zero'),
           ('a in 1:3', '${id}', 'needs a model source'), ('a in 1:3', '${__import__("os")}', 'Only numbers'),
           ('a in 0:0.5:0.25', '${a:d}', 'whole number'), ('a in 1:3', '${a+}', 'Bad expression')]
    for sources, template, text in bad:
        ran = []
        raises(lambda: fe.run_loop(build(sources), template, lambda: [], ran.append, lambda t: None), text)
        assert ran == [], 'nothing may run: %s' % template
    # an error that only occurs on a later iteration is reported with that iteration
    raises(lambda: commands('s in 1,2,x', 'v ${s*2}'), 'iteration 3: s=x')
    raises(lambda: fe.run_loop(build('a in 1:2'), '  ', lambda: [], None, print), 'empty')
    print('placeholder errors ok')


def check_output_ids():
    ids = [(i,) for i in range(1, 6)]
    t = 'shape ellipsoid coordinateSystem #$ modelId #?'
    c = commands('#1-5', t, existing=ids)
    assert [x.split('modelId ')[1] for x in c] == ['#6', '#7', '#8', '#9', '#10'] and 'coordinateSystem #4' in c[3]
    c = commands('#1-2', t, existing=[(1,), (2,), (4,)])                   # lowest unused, like ChimeraX
    assert [x.split('modelId ')[1] for x in c] == ['#3', '#5']
    c = commands('#1-3', t.replace('#?', '#?.?'), existing=ids[:3])
    assert [x.split('modelId ')[1] for x in c] == ['#4.1', '#4.2', '#4.3']
    c = commands('#1-3', t.replace('#?', '#10.?'), existing=ids[:3] + [(10,), (10, 1), (10, 2)])
    assert [x.split('modelId ')[1] for x in c] == ['#10.3', '#10.4', '#10.5']
    c = commands('#1-3', t.replace('#?', '#?.?'), existing=ids[:3] + [(4,), (4, 1)])
    assert c[0].endswith('#5.1')
    c = commands('#1-3', 'make modelId #?.?.?', existing=ids[:3])
    assert [x.split('modelId ')[1] for x in c] == ['#4.1.1', '#4.1.2', '#4.1.3']
    c = commands('#1-3', 'make modelId #?.2', existing=ids[:3])
    assert [x.split('modelId ')[1] for x in c] == ['#4.2', '#5.2', '#6.2']
    c = commands('#1-2', 'shape modelId #?; color #? red; shape modelId #?.? ; close #?.?', existing=ids[:2])
    assert c[0] == 'shape modelId #3; color #3 red; shape modelId #4.1 ; close #4.1'
    assert c[1] == 'shape modelId #5; color #5 red; shape modelId #4.2 ; close #4.2'
    # no model source needed for output ids: numbers drive the loop
    c = commands('r in 30:50:10', 'shape sphere radius ${r} modelId #?', existing=[(1,)])
    assert c == ['shape sphere radius 30 modelId #2', 'shape sphere radius 40 modelId #3',
                 'shape sphere radius 50 modelId #4']
    print('output ids ok')


def check_failure_handling():
    ids = [(i,) for i in range(1, 5)]
    t = 'shape coordinateSystem #$ modelId #?'
    try:
        loop('m in #1-4, a in 1:4', t, existing=ids, fail_on=(2,))
    except fe.LoopStopped as e:
        assert (e.iteration, e.count, e.label) == (2, 4, 'm=#2, a=2') and 'boom 2' in str(e)
    else:
        raise AssertionError('should stop')
    cmds, fails, alloc, s = loop('#1-4', t, existing=ids, fail_on=(2,), stop=False)
    assert [(f[0], f[1]) for f in fails] == [(2, 'v=#2')] and len(cmds) == 4
    assert [c.split('modelId ')[1] for c in cmds] == ['#5', '#6', '#7', '#8']     # a gap, nothing shifts
    assert (6,) not in s.ids and (7,) in s.ids
    print('failure handling ok')


def check_prepare_gets_allocated_ids():
    ids = [(1,), (2,), (3,)]
    seen = []
    fe.run_loop(build('#1-3'), 'shape coordinateSystem #$ modelId #?.?; color #?.? red', lambda: ids,
                lambda c: None, lambda t: None, prepare=seen.append)
    assert seen == [[(4, 1)], [(4, 2)], [(4, 3)]], seen        # same pattern twice: one ID per iteration
    seen.clear()
    fe.run_loop(build('#1-2'), 'a modelId #?; b modelId #9.?', lambda: ids, lambda c: None,
                lambda t: None, prepare=seen.append)
    assert seen == [[(4,), (9, 1)], [(5,), (9, 2)]], seen
    seen.clear()
    fe.run_loop(build('#1-2'), 'volume #$ level 3', lambda: ids, lambda c: None, lambda t: None,
                prepare=seen.append)
    assert seen == [[], []]
    seen.clear()
    fe.run_loop(build('#1-2'), 'a modelId #?.?', lambda: ids, None, lambda t: None, prepare=seen.append)
    assert seen == [], 'a dry run prepares nothing'
    # the parent must exist before the command that uses it runs
    order = []
    fe.run_loop(build('#1-2'), 'shape modelId #?.?', lambda: ids, lambda c: order.append('run ' + c),
                lambda t: None, prepare=lambda i: order.append('prepare %s' % i))
    assert order[:2] == ['prepare [(4, 1)]', 'run shape modelId #4.1'], order
    # a failing prepare is reported like a failing command, with the iteration
    def boom(i):
        raise RuntimeError('cannot make parent')
    try:
        fe.run_loop(build('#1-2'), 'a modelId #?.?', lambda: ids, lambda c: None, lambda t: None, prepare=boom)
    except fe.LoopStopped as e:
        assert e.iteration == 1 and 'cannot make parent' in str(e)
    else:
        raise AssertionError('prepare errors must stop the loop')
    print('prepare ok')


def check_dry_run():
    ids = [(i,) for i in range(1, 4)]
    t = 'shape coordinateSystem #$ modelId #?'
    real = commands('#1-3', t, existing=ids)
    out = []
    dry = fe.run_loop(build('#1-3'), t, lambda: ids, None, out.append)[0]
    assert dry == real and len(out) == 3 and out[0].startswith('1/3')
    print('dry run ok')


def check_submodels_and_sorting():
    v = build('#5')
    assert [x[0] for x in v[0].values] == [(5,)]
    v = build('#5', submodels=True)
    assert [x[0] for x in v[0].values] == [(5, 1), (5, 2)]
    v = build('#5.1-3')
    assert [x[0] for x in v[0].values] == [(5, 1), (5, 2), (5, 3)]
    assert [x[0] for x in build('#1,3,7')[0].values] == [(1,), (3,), (7,)]
    assert fe.topmost_ids([(5,), (5, 1), (5, 2, 1), (6,)]) == [(5,), (6,)]
    assert fe.topmost_ids([(5, 1), (5, 2), (5, 2, 1)]) == [(5, 1), (5, 2)]
    print('submodels and sorting ok')


def check_combined_example():
    c = commands('m in #1-3, r in 30:50:10, c in red,green,blue',
                 'shape sphere radius ${r} coordinateSystem #$ modelId #?; color #? ${c}',
                 existing=[(1,), (2,), (3,)])
    assert c == ['shape sphere radius 30 coordinateSystem #1 modelId #4; color #4 red',
                 'shape sphere radius 40 coordinateSystem #2 modelId #5; color #5 green',
                 'shape sphere radius 50 coordinateSystem #3 modelId #6; color #6 blue']
    c = commands('c in "0,0,5","10,0,5"', 'shape sphere center ${c}')
    assert c == ['shape sphere center 0,0,5', 'shape sphere center 10,0,5']
    c = fe.run_loop(fe.build_variables('p in 0,0,5|10,0,5', fake_resolve, '|'), 'x ${p}',
                    lambda: [], None, lambda t: None)[0]
    assert c == ['x 0,0,5', 'x 10,0,5']
    assert not fe.uses_placeholders('volume #1 level 3') and fe.uses_placeholders('a ${i}')
    print('combined example ok')


if __name__ == '__main__':
    check_command_start()
    check_split_sources()
    check_ranges()
    check_lists()
    check_lockstep()
    check_zip_mode()
    check_placeholders()
    check_placeholder_errors()
    check_output_ids()
    check_failure_handling()
    check_prepare_gets_allocated_ids()
    check_dry_run()
    check_submodels_and_sorting()
    check_combined_example()
