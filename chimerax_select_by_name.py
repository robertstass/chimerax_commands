#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Select models by name, using simple wildcards or an explicit regular expression.
Used like the `select` command itself: add / subtract / intersect work as they do there.

    select by name "J263_*.mrc"
    select by name add "J263_*.mrc"
    select by name subtract regex "J263_.*\\.mrc"
    select by name intersect "*.mrc"

Selections of more than spec_chunks.MAX_MODELS_PER_COMMAND models are split over several commands (see below).

Load at startup with `open /path/to/chimerax_select_by_name.py`.
The matching helpers do not need ChimeraX, so they can be tested with plain Python.
"""

import fnmatch
import re

# ChimeraX fails with "RecursionError: maximum recursion depth exceeded" when one command names too many
# models, so long lists are split over several commands; the limit is
# chimerax_custom_utils.spec_chunks.MAX_MODELS_PER_COMMAND.
from chimerax_custom_utils import spec_chunks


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


def selection_commands(mode, ids, max_models=None):
    """The `select` commands for 'add', 'subtract' or a plain replace ('') of the given ids, split so that
    no command names more than max_models models.  A replace becomes one replace followed by adds.
    (A single command, as from selection_command, when the ids fit in one.)  'intersect' cannot be split
    this way, since intersecting with one chunk after another would keep only models in every chunk; for
    that see intersect_drop_ids.  An empty id list gives the same single command as selection_command."""
    parts = spec_chunks.chunks(ids, max_models)
    if len(parts) <= 1:
        command = selection_command(mode, ids)
        return [command] if command else []
    if mode == 'intersect':
        raise ValueError("intersect cannot be split into chunks; use intersect_drop_ids")
    # a replace only replaces with the first chunk
    return [selection_command(mode if (mode or n == 0) else 'add', part) for n, part in enumerate(parts)]


def _key(id_string):
    return tuple(int(part) for part in id_string.split('.'))


def intersect_drop_ids(matched_ids, selected_ids):
    """For an intersect that is too long for one command: the ids to subtract from the selection instead.

    Intersecting with a union is the same as removing everything selected that is not in the union, and the
    models that are selected are a short list to name, in chunks.  A model counts as matching if its name
    matched or an ancestor's did, because `#3` in a spec covers its submodels `#3.1` ...  A model that does
    not match but has matching submodels can't be named without taking the submodels with it, so it is left
    alone and returned separately (second return value) so the caller can say so.

    Returns (ids to subtract, ids that had to be left selected)."""
    matched = set(_key(i) for i in matched_ids)
    has_matching_descendant = set()
    for key in matched:
        for n in range(1, len(key)):
            has_matching_descendant.add(key[:n])
    drop, kept = [], []
    for id_string in selected_ids:
        key = _key(id_string)
        if any(key[:n] in matched for n in range(1, len(key) + 1)):
            continue                                       # matches (itself or via an ancestor): stays
        if key in has_matching_descendant:
            kept.append(id_string)
        else:
            drop.append(id_string)
    return drop, kept


def _selected_model_ids(session):
    return [m.id_string for m in session.selection.models() if getattr(m, 'id_string', None)]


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
    if mode == 'intersect' and len(spec_chunks.chunks(ids)) > 1:
        drop, kept = intersect_drop_ids(ids, _selected_model_ids(session))
        commands = selection_commands('subtract', drop)
        if kept:
            session.logger.warning("select by name intersect: %d non-matching model(s) with matching submodels "
                                   "were left selected: %s" % (len(kept), ', '.join('#' + i for i in kept)))
    else:
        commands = selection_commands(mode, ids)
    for command in commands:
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
