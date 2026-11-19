#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Select models by name, using simple wildcards or an explicit regular expression.
Used like the `select` command itself: add / subtract / intersect work as they do there.

    select by name "J263_*.mrc"
    select by name add "J263_*.mrc"
    select by name subtract regex "J263_.*\\.mrc"
    select by name intersect "*.mrc"

Load at startup with `open /path/to/chimerax_select_by_name.py`.
The matching helpers do not need ChimeraX, so they can be tested with plain Python.
"""

import fnmatch
import re


def make_matcher(pattern=None, regex=None, case_sensitive=True):
    """Return a function name -> bool.

    `pattern` is a shell-style wildcard (* ? [seq]) that must match the whole model name.
    `regex` is a regular expression that may match anywhere in the name (re.search).
    Exactly one of the two must be given.  Raises ValueError on bad input.
    """
    if (pattern is None) == (regex is None):
        raise ValueError("Give exactly one of a wildcard pattern or regex "
                         "(e.g. select by name \"*.mrc\"  or  select by name regex \"J263_.*\").")
    flags = 0 if case_sensitive else re.IGNORECASE
    if regex is not None:
        try:
            compiled = re.compile(regex, flags)
        except re.error as error:
            raise ValueError("Invalid regular expression %r: %s" % (regex, error))
        return lambda name: compiled.search(name) is not None
    compiled = re.compile(fnmatch.translate(pattern), flags)
    return lambda name: compiled.match(name) is not None


def matching_ids(models, matcher):
    """Ids (e.g. '3' or '3.2') of models whose name matches, in model order."""
    ids = []
    for m in models:
        id_string = getattr(m, 'id_string', None)
        if not id_string:                       # not part of the model tree
            continue
        if matcher(m.name or ''):
            ids.append(id_string)
    return ids


def selection_command(mode, ids):
    """The `select` command to run for a mode ('', 'add', 'subtract', 'intersect') and model ids,
    or None when there is nothing to do.  An empty match replaces/intersects to an empty selection."""
    if not ids:
        return 'select clear' if mode in ('', 'intersect') else None
    # ' | ' (union) rather than commas, which would mean something else for submodel ids like 1.2
    spec = ' | '.join('#' + i for i in ids)
    return 'select %s%s' % (mode + ' ' if mode else '', spec)


def _select(session, mode, pattern, regex, caseSensitive):
    from chimerax.core.commands import run
    from chimerax.core.errors import UserError

    try:
        matcher = make_matcher(pattern, regex, caseSensitive)
    except ValueError as error:
        raise UserError(str(error))

    ids = matching_ids(session.models.list(), matcher)
    what = ('regex %r' % regex) if regex is not None else ('pattern %r' % pattern)
    if not ids:
        session.logger.warning("select by name: no models match %s" % what)
    command = selection_command(mode, ids)
    if command:
        run(session, command, log=False)
    if ids:
        session.logger.info("select by name%s: %d model(s) match %s: %s"
                            % (' ' + mode if mode else '', len(ids), what, ', '.join('#' + i for i in ids)))


def select_by_name(session, pattern=None, regex=None, caseSensitive=True):
    _select(session, '', pattern, regex, caseSensitive)


def select_by_name_add(session, pattern=None, regex=None, caseSensitive=True):
    _select(session, 'add', pattern, regex, caseSensitive)


def select_by_name_subtract(session, pattern=None, regex=None, caseSensitive=True):
    _select(session, 'subtract', pattern, regex, caseSensitive)


def select_by_name_intersect(session, pattern=None, regex=None, caseSensitive=True):
    _select(session, 'intersect', pattern, regex, caseSensitive)


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, StringArg, BoolArg

    for name, function, text in (
            ('select by name', select_by_name, 'Select models by name'),
            ('select by name add', select_by_name_add, 'Add models matching a name to the selection'),
            ('select by name subtract', select_by_name_subtract, 'Remove models matching a name from the selection'),
            ('select by name intersect', select_by_name_intersect, 'Keep only selected models matching a name')):
        desc = CmdDesc(
            optional=[('pattern', StringArg)],
            keyword=[('regex', StringArg), ('caseSensitive', BoolArg)],
            synopsis=text + ': wildcard pattern (matches the whole name) or regex.')
        register(name, desc, function, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
