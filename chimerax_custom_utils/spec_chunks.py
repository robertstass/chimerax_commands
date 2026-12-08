"""Split long model lists over several commands.

ChimeraX fails with "RecursionError: maximum recursion depth exceeded" when one command names too many
models (`select #1 | #2 | ...`, `hide #!1 | #!2 | ... models`).  Scripts that join model ids into a spec
use `chunks` to keep each command short:

    from chimerax_custom_utils.spec_chunks import chunks
    for part in chunks(ids):
        run(session, 'hide ' + ' | '.join('#!%s' % i for i in part) + ' models', log=False)

No ChimeraX needed, so it can be tested with plain Python.
"""

# Most models named in one command.  Find the size at which ChimeraX stumbles on your machine and keep
# this comfortably below it.  (It counts models, i.e. `|` separated terms, not characters.)
MAX_MODELS_PER_COMMAND = 200


def chunks(items, max_models=None):
    """`items` as a list of lists of at most max_models (default MAX_MODELS_PER_COMMAND, read at call
    time) items each, in order.  No items gives no chunks."""
    if max_models is None:
        max_models = MAX_MODELS_PER_COMMAND
    items = list(items)
    return [items[start:start + max_models] for start in range(0, len(items), max_models)]
