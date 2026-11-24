"""Run any ChimeraX command once per item of one or more sources (models, numeric ranges, lists).

    for each #1-5 "shape ellipsoid radius 40,40,55 coordinateSystem #$ modelId #?"
    for each m in #1-5, r in 30:70:10 "shape sphere radius ${r} coordinateSystem #$ modelId #?.?"
    for each a in 0:90:15 "turn y 15; save rot_${i:03d}.png"
    for each c in red,green,blue "color #1 ${c}; save ${c}.png"

Sources (each is `name in source`; a single unnamed source is called v):
    #1-5, #5.1-3, sel   models (any model spec; sorted by ID, a model whose parent is also named
                        is left out, so #5 is one model and #5.1-3 is three; `submodels true`
                        loops over the direct submodels of each named model instead)
    0:90:15             numbers from start to stop (inclusive) in steps of 15; 0:90 steps by 1;
                        0:90:n=7 gives 7 evenly spaced values; 90:0:-30 counts down
    red,green,blue      a list, split at the delimiter (default comma, `delimiter |` to change);
                        quote items that contain it: p in "0,0,5","10,0,5"
Several sources run in lockstep (first with first, ...): they must have the same number of values,
or one value, which is then used every time.  Anything else is an error before anything runs,
unless `zip true` is given: then the loop stops at the shortest source, like Python's zip, and a
warning says which values of the longer sources were left unused.

Placeholders in the command:
    #$                 the first model source's current model, e.g. #3 or #5.2 (#$.1 = submodel 1)
    ${id} ${name}      its number without '#' and its name
    ${m}  ${m.name}    the current value of source m (for a model: 5.2 / its name)
    ${i}  ${n}         loop position (1, 2, 3 ...) and the number of iterations
    ${a*2+1} ${i+10}   arithmetic (+ - * / // %, brackets) on numeric sources, i and n
    ${a:.1f} ${i:03d}  Python-style number formats after a colon
    #?   #?.?   #10.?  output model IDs: each ? is the next free number.  #? gives #6, #7, #8 ...
                       (lowest unused top-level number, as ChimeraX would pick); #?.? one new
                       parent then #6.1, #6.2 ...; #10.? the next free submodels of #10.
                       The same pattern twice in one command is the same ID; different patterns
                       get different IDs.  A parent that does not exist yet (#6 for #6.1) is made
                       as an empty model before the command runs, because ChimeraX refuses to
                       add #6.1 without it.  IDs handed out are remembered, so a failed command
                       leaves a gap instead of shifting the later outputs.
Placeholders are expanded by the outermost loop only (loops cannot be nested), and every
iteration is expanded first, so mistakes are reported before the first command runs.
Other options: zip true (see above), dryRun true (print the commands only), stopOnError false (carry on and report all
failures at the end), log false (do not echo each command).
The parsing and expansion logic has no ChimeraX dependency so it can be tested with plain Python.
"""

import ast
import math
import operator
import re

_NUMBER = r'[+-]?(?:\d+\.?\d*|\.\d+)'
_RANGE = re.compile('^(%s):(%s)(?::(%s|n=\\d+))?$' % (_NUMBER, _NUMBER, _NUMBER))
_NAMED = re.compile(r'^([A-Za-z_]\w*)\s+in\s+(.+)$', re.S)
_BARE = re.compile(r'\s*([A-Za-z_]\w*)(?:\.(id|name))?\s*$')
RESERVED = ('i', 'n', 'id', 'name', 'in')
MAX_VALUES = 100000

# One pass over the template, so text inserted by one placeholder is never re-expanded.
_PLACEHOLDER = re.compile(
    r'(?P<brace>\$\{(?P<body>[^}]*)\})'
    r'|(?P<out>#(?=[\d.?]*\?)(?:\d+|\?)(?:\.(?:\d+|\?))*(?![\w?]))'
    r'|(?P<cur>#\$(?!\{))')


def id_string(model_id):
    return '.'.join(str(i) for i in model_id)


def topmost_ids(ids):
    """Sorted unique id tuples, minus any whose parent (at any level) is also present."""
    present = set(ids)
    return [i for i in sorted(present)
            if not any(i[:k] in present for k in range(1, len(i)))]


# ---------------------------------------------------------------------------------------------
# Parsing the sources
# ---------------------------------------------------------------------------------------------

def find_command_start(text):
    """Index of the quote that opens the command in `<sources> "<command>" ...`.  Quotes that
    follow `in` or a comma belong to a list item and are skipped."""
    i = 0
    while i < len(text):
        c = text[i]
        if c in '"\'':
            before = text[:i].rstrip()
            if not before:
                raise ValueError('Expected loop sources before the quoted command')
            if before.endswith(',') or re.search(r'(?:^|\s)in$', before):
                j = text.find(c, i + 1)
                if j < 0:
                    raise ValueError('Unterminated quote in loop sources')
                i = j + 1
                continue
            return i
        i += 1
    raise ValueError('Expected the command to repeat, in quotes, after the loop sources')


def split_sources(text):
    """'m in #1-5, a in 0:90:15' -> [('m', '#1-5'), ('a', '0:90:15')];  a lone source with no
    'name in' gives [(None, text)].  A comma followed by a space only separates sources where
    the next piece starts with `name in`, so 'c in red, green, blue' is one list."""
    fragments, cur, quote = [], [], None
    for k, c in enumerate(text):
        if quote:
            cur.append(c)
            quote = None if c == quote else quote
        elif c in '"\'':
            quote = c
            cur.append(c)
        elif c == ',' and k + 1 < len(text) and text[k + 1].isspace():
            fragments.append(''.join(cur))
            cur = []
        else:
            cur.append(c)
    if quote:
        raise ValueError('Unterminated quote in loop sources')
    fragments.append(''.join(cur))
    entries = []
    for fragment in (f.strip() for f in fragments):
        named = _NAMED.match(fragment)
        if named:
            if entries and entries[0][0] is None:
                raise ValueError('Cannot mix an unnamed source with "name in source" ones')
            entries.append((named.group(1), named.group(2).strip()))
        elif entries:           # 'red, green': the rest of the previous list
            entries[-1] = (entries[-1][0], entries[-1][1] + ',' + fragment)
        else:
            entries.append((None, fragment))
    if not entries or not any(v for _, v in entries):
        raise ValueError('No loop sources given')
    return entries


def _number(text):
    text = str(text).strip()
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            raise ValueError('"%s" is not a number' % text)


def expand_range(text):
    m = _RANGE.match(text.strip())
    if not m:
        raise ValueError('Bad range "%s" (use start:stop, start:stop:step or start:stop:n=count)' % text)
    start, stop, step = _number(m.group(1)), _number(m.group(2)), m.group(3)
    if step is not None and step.startswith('n='):
        count = int(step[2:])
        if count < 1:
            raise ValueError('Range "%s": n must be at least 1' % text)
        if count > MAX_VALUES:
            raise ValueError('Range "%s" has too many values' % text)
        if count == 1:
            return [start]
        return [start + k * (stop - start) / (count - 1) for k in range(count)]
    step = _number(step) if step is not None else (1 if stop >= start else -1)
    if step == 0:
        raise ValueError('Range "%s": step cannot be 0' % text)
    if (stop - start) * step < 0:
        raise ValueError('Range "%s": step %s never reaches %s' % (text, step, stop))
    count = int(math.floor((stop - start) / step + 1e-9)) + 1
    if count > MAX_VALUES:
        raise ValueError('Range "%s" has too many values' % text)
    return [start + k * step for k in range(count)]


def split_list(text, delimiter=','):
    """Split at the delimiter (outside quotes); whitespace around items is dropped and quotes
    protect an item (and are removed)."""
    if not delimiter:
        raise ValueError('The delimiter cannot be empty')
    items, cur, quote, quoted, k = [], '', None, False, 0

    def finish():
        item = cur if quoted else cur.strip()
        if item == '':
            raise ValueError('Empty item in list "%s"' % text)
        items.append(item)

    while k < len(text):
        c = text[k]
        if quote:
            if c == quote:
                quote = None
            else:
                cur += c
        elif c in '"\'':
            quote, quoted = c, True
        elif text.startswith(delimiter, k):
            finish()
            cur, quoted = '', False
            k += len(delimiter)
            continue
        else:
            cur += c
        k += 1
    if quote:
        raise ValueError('Unterminated quote in list "%s"' % text)
    finish()
    return items


def is_model_source(text):
    t = text.strip()
    return t.startswith('#') or t == 'sel'


class Variable:
    """kind 'model': values are (id_tuple, name);  'range': numbers;  'list': strings."""

    def __init__(self, name, kind, values):
        self.name, self.kind, self.values = name, kind, values

    def value(self, k):
        """Value for iteration k (0-based); a single value is used every time."""
        return self.values[0] if len(self.values) == 1 else self.values[k]


def _show(variable, value):
    return '#' + id_string(value[0]) if variable.kind == 'model' else _render(value)


def zip_variables(variables, warn):
    """Cut every source with more than one value down to the shortest such source (sources with
    exactly one value are still used every time) and warn about what was left out."""
    lengths = [len(v.values) for v in variables if len(v.values) > 1]
    keep = min(lengths) if lengths else 1
    notes = []
    for v in variables:
        if len(v.values) > keep > 0 and len(v.values) > 1:
            unused = v.values[keep:]
            shown = ', '.join(_show(v, x) for x in unused[:6]) + (' ...' if len(unused) > 6 else '')
            notes.append('%s: %d of %d values unused (%s)' % (v.name, len(unused), len(v.values), shown))
            v.values = v.values[:keep]
    if notes and warn:
        warn('zip: looping over the first %d value(s), the shortest source; %s' % (keep, '; '.join(notes)))


def build_variables(text, resolve_models, delimiter=',', submodels=False, zip_mode=False, warn=None):
    """text: the sources.  resolve_models(spec, submodels) -> [(id_tuple, name)] (raises
    ValueError when nothing matches).  Returns the variables; raises ValueError for bad input.
    With zip_mode, sources of different lengths are cut to the shortest (warn(text) says what
    was dropped) instead of being an error."""
    variables = []
    for name, source in split_sources(text):
        name = name or 'v'
        if not re.fullmatch(r'[A-Za-z_]\w*', name) or name in RESERVED:
            raise ValueError('"%s" cannot be used as a variable name (reserved: %s)'
                             % (name, ', '.join(RESERVED)))
        if any(v.name == name for v in variables):
            raise ValueError('Variable "%s" is defined twice' % name)
        if is_model_source(source):
            variables.append(Variable(name, 'model', resolve_models(source, submodels)))
        elif _RANGE.match(source):
            variables.append(Variable(name, 'range', expand_range(source)))
        else:
            variables.append(Variable(name, 'list', split_list(source, delimiter)))
    if zip_mode:
        zip_variables(variables, warn)
        return variables
    counts = {v.name: len(v.values) for v in variables}
    total = max(counts.values())
    odd = [n for n, c in counts.items() if c not in (1, total)]
    if odd:
        raise ValueError('Sources must have the same number of values (or exactly one): %s.  '
                         'Use "zip true" to stop at the shortest instead'
                         % ', '.join('%s has %d' % (n, c) for n, c in counts.items()))
    return variables


def iteration_count(variables):
    return max(len(v.values) for v in variables)


# ---------------------------------------------------------------------------------------------
# Expanding the command
# ---------------------------------------------------------------------------------------------

class OutputAllocator:
    """Hands out unused model IDs for '#?'-style patterns.

    existing_ids: callable returning the id tuples currently in use (asked afresh each time).
    Every ID handed out is also remembered, so a command that fails to create its model leaves
    a gap instead of shifting every later output, and dry runs give the IDs a real run would."""

    def __init__(self, existing_ids):
        self._existing = existing_ids
        self._reserved = set()
        self._prefix = {}           # pattern -> resolved leading part, fixed for the whole loop
        self._current = {}          # pattern -> id used in this iteration
        self.allocated = []         # (iteration, pattern, '#id') in order

    def next_iteration(self):
        self._current = {}

    def _used(self):
        return set(map(tuple, self._existing())) | self._reserved

    def _first_free(self, prefix):
        used, k = self._used(), 1
        while prefix + (k,) in used:
            k += 1
        return k

    def resolve(self, pattern, iteration=0):
        if pattern in self._current:
            return self._current[pattern]
        parts = pattern[1:].split('.')
        last = max(k for k, p in enumerate(parts) if p == '?')
        if pattern not in self._prefix:
            prefix = ()
            for p in parts[:last]:
                if p == '?':        # a new container: this level's number must be unused
                    prefix += (self._first_free(prefix),)
                    self._reserved.add(prefix)
                else:
                    prefix += (int(p),)
            self._prefix[pattern] = prefix
        prefix = self._prefix[pattern]
        tail = tuple(int(p) for p in parts[last + 1:])
        here = prefix + (self._first_free(prefix),)
        full = here + tail
        self._reserved.update((here, full))
        text = '#' + id_string(full)
        self._current[pattern] = text
        self.allocated.append((iteration, pattern, text))
        return text


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def _evaluate(expression, lookup):
    """Arithmetic only: numbers, names (via lookup), + - * / // % and brackets."""
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except SyntaxError:
        raise ValueError('Bad expression "${%s}"' % expression)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            return lookup(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = ev(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            try:
                return _BINARY[type(node.op)](ev(node.left), ev(node.right))
            except ZeroDivisionError:
                raise ValueError('Division by zero in "${%s}"' % expression)
        raise ValueError('Only numbers, variables and + - * / // %% are allowed in "${%s}"' % expression)
    return ev(tree)


def _render(value):
    if isinstance(value, float):
        return format(value, '.10g')
    return str(value)


def _format(value, spec):
    if isinstance(value, str) and spec[-1:] in tuple('bdeEfFgGnoxX%'):
        value = _number(value)
    if isinstance(value, float) and spec[-1:] == 'd':
        if value != int(value):
            raise ValueError('Cannot format %s as a whole number (:%s)' % (_render(value), spec))
        value = int(value)
    try:
        return format(value, spec)
    except ValueError:
        raise ValueError('Bad format ":%s"' % spec)


def expand_command(template, index, count, variables, allocator):
    """Fill in the placeholders for iteration `index` (1-based)."""
    k = index - 1
    by_name = {v.name: v for v in variables}
    first_model = next((v for v in variables if v.kind == 'model'), None)

    def model(var, attribute='id'):
        mid, name = var.value(k)
        return str(name) if attribute == 'name' else id_string(mid)

    def need_model(what):
        if first_model is None:
            raise ValueError('%s needs a model source, e.g. "m in #1-5"' % what)
        return first_model

    def numeric(name):
        if name == 'i':
            return index
        if name == 'n':
            return count
        if name not in by_name:
            raise ValueError('Unknown variable "%s" (have: %s)' % (name, ', '.join(['i', 'n'] + list(by_name))))
        var = by_name[name]
        if var.kind == 'model':
            raise ValueError('Model variable "%s" cannot be used in arithmetic' % name)
        value = var.value(k)
        return value if isinstance(value, (int, float)) else _number(value)

    def brace(body):
        expression, colon, spec = body.partition(':')
        bare = _BARE.match(expression)
        if bare and bare.group(1) in ('id', 'name'):
            value = model(need_model('${%s}' % bare.group(1)), bare.group(1))
        elif bare and bare.group(1) in by_name:
            var = by_name[bare.group(1)]
            if bare.group(2) and var.kind != 'model':
                raise ValueError('"%s" is not a model, so it has no .%s' % (var.name, bare.group(2)))
            value = model(var, bare.group(2) or 'id') if var.kind == 'model' else var.value(k)
        else:
            value = numeric(bare.group(1)) if bare and bare.group(1) in ('i', 'n') else \
                _evaluate(expression, numeric)
        return _format(value, spec.strip()) if colon and spec.strip() else _render(value)

    def replace(m):
        if m.group('cur'):
            return '#' + model(need_model('#$'))
        if m.group('out'):
            return allocator.resolve(m.group('out'), index)
        return brace(m.group('body'))

    return _PLACEHOLDER.sub(replace, template)


def uses_placeholders(template):
    return _PLACEHOLDER.search(template) is not None


def describe_iteration(variables, index):
    k = index - 1
    parts = []
    for v in variables:
        value = v.value(k)
        parts.append('%s=%s' % (v.name, '#' + id_string(value[0]) if v.kind == 'model' else _render(value)))
    return ', '.join(parts)


class LoopStopped(Exception):
    def __init__(self, iteration, count, label, original):
        super().__init__(str(original))
        self.iteration, self.count, self.label, self.original = iteration, count, label, original


def run_loop(variables, template, existing_ids, runner, report, stop_on_error=True, prepare=None):
    """runner(command) runs one command (None: dry run, report only).  report(text) logs a line.
    prepare(id_tuples), if given, is called just before each command with the output IDs that
    iteration allocated (#? patterns), e.g. to create missing parent models.
    Returns (commands, failures, allocator).  Every iteration is expanded (with a throwaway
    allocator) before anything runs, so bad placeholders are reported up front."""
    if not template.strip():
        raise ValueError('The command to repeat is empty')
    count = iteration_count(variables)
    check = OutputAllocator(lambda: [])
    for index in range(1, count + 1):
        check.next_iteration()
        try:
            expand_command(template, index, count, variables, check)
        except ValueError as error:
            raise ValueError('%s (iteration %d: %s)' % (error, index, describe_iteration(variables, index)))
    allocator = OutputAllocator(existing_ids)
    commands, failures = [], []
    for index in range(1, count + 1):
        allocator.next_iteration()
        command = expand_command(template, index, count, variables, allocator)
        commands.append(command)
        if runner is None:
            report('%d/%d  %s' % (index, count, command))
            continue
        try:
            if prepare:
                prepare([tuple(int(i) for i in text[1:].split('.'))
                         for step, _, text in allocator.allocated if step == index])
            runner(command)
        except Exception as error:
            label = describe_iteration(variables, index)
            if stop_on_error:
                raise LoopStopped(index, count, label, error)
            failures.append((index, label, error))
            report('FAILED %d/%d (%s): %s' % (index, count, label, error))
    return commands, failures, allocator


# ---------------------------------------------------------------------------------------------
# ChimeraX side
# ---------------------------------------------------------------------------------------------

def _targets(session, objects, submodels):
    models = {}
    for m in objects.models:
        if m.id:
            models[tuple(m.id)] = m
    for s in objects.atoms.unique_structures:
        if s.id:
            models[tuple(s.id)] = s
    if not models:
        raise ValueError('no models matched')
    chosen = [(i, models[i]) for i in topmost_ids(models)]
    if not submodels:
        return [(i, m.name) for i, m in chosen]
    out = []
    for i, m in chosen:
        children = sorted((tuple(c.id), c) for c in m.child_models() if c.id)
        if not children:
            session.logger.warning('for each: #%s has no submodels, skipped' % id_string(i))
        out.extend((ci, c.name) for ci, c in children)
    if not out:
        raise ValueError('none of the models has submodels')
    return out


def for_each(session, sources, command, delimiter=',', submodels=False, zip=False,
             stop_on_error=True, dry_run=False, log=True):
    from chimerax.core.errors import UserError
    from chimerax.core.commands import run, ObjectsArg
    from chimerax_custom_utils.model_ids import ensure_parents

    def resolve(spec, with_submodels):
        objects, used, rest = ObjectsArg.parse(spec, session)
        if rest.strip():
            raise ValueError('Unexpected text "%s" after model spec "%s"' % (rest.strip(), used.strip()))
        return _targets(session, objects, with_submodels)

    def existing():
        return [tuple(m.id) for m in session.models.list() if getattr(m, 'id', None)]

    runner = None if dry_run else (lambda text: run(session, text, log=log))
    try:
        variables = build_variables(sources, resolve, delimiter, submodels, zip_mode=zip,
                                    warn=lambda text: session.logger.warning('for each: ' + text))
        if not uses_placeholders(command):
            session.logger.warning('for each: the command has no placeholder (#$, #?, ${i}, ${name}), '
                                   'so it will run %d identical times' % iteration_count(variables))
        commands, failures, allocator = run_loop(
            variables, command, existing, runner,
            lambda text: session.logger.info('for each (dry run): ' + text),
            stop_on_error=stop_on_error,
            # ChimeraX refuses #6.1 when #6 does not exist, so make the parents (#?.?) first
            prepare=None if dry_run else
            (lambda ids: [ensure_parents(session, i, 'for each') for i in ids]))
    except ValueError as error:
        if isinstance(error, UserError):
            raise
        raise UserError('for each: %s' % error)
    except LoopStopped as stop:
        message = ('for each stopped at %d of %d (%s): %s'
                   % (stop.iteration, stop.count, stop.label, stop.original))
        if isinstance(stop.original, UserError):
            raise UserError(message) from stop.original
        session.logger.error(message)
        raise stop.original
    outputs = ''
    if allocator.allocated:
        outputs = '; output IDs ' + ' '.join(dict.fromkeys(t for _, _, t in allocator.allocated))
    session.logger.info('for each: %s %d command(s)%s' % (
        'would run' if dry_run else 'ran', len(commands) - len(failures), outputs))
    if failures:
        raise UserError('for each: %d of %d commands failed (%s)' % (
            len(failures), len(commands), '; '.join(label for _, label, _ in failures)))
    return commands


def register_command(logger):
    from chimerax.core.commands import (CmdDesc, register, StringArg, BoolArg, Annotation,
                                        AnnotationError)

    class SourcesArg(Annotation):
        """Everything up to the quoted command: `m in #1-5, a in 0:90:15`, `#1-5`, `c in red,blue`."""
        name = 'loop sources such as "m in #1-5, a in 0:90:15"'

        @staticmethod
        def parse(text, session):
            start = len(text) - len(text.lstrip())
            try:
                end = start + find_command_start(text[start:])
            except ValueError as error:
                raise AnnotationError(str(error))
            return text[start:end].strip(), text[:end], text[end:]

    desc = CmdDesc(required=[('sources', SourcesArg), ('command', StringArg)],
                   keyword=[('delimiter', StringArg), ('submodels', BoolArg), ('zip', BoolArg),
                            ('stop_on_error', BoolArg), ('dry_run', BoolArg), ('log', BoolArg)],
                   synopsis='Run a quoted command once per model / number / list item: #$ is the '
                            'model, ${name} a variable, #? an output model ID, ${i} the loop count')
    register('for each', desc, for_each, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
