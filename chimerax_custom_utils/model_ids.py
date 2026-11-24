"""Shared handling of a `modelId` keyword for commands that create a model.

    from chimerax_custom_utils.model_ids import model_id_arg, sorted_inputs, output_ids_for

    keyword=[..., ('model_id', model_id_arg())]               # in register_command
    volumes = sorted_inputs(volumes, 'automask')               # several maps, in model-ID order
    ids = output_ids_for(session, len(volumes), model_id, 'automask')   # checked before any work
    ensure_parents(session, ids[k], 'automask')                # just before making each output
    volume_from_grid_data(grid, session, model_id=ids[k])      # for the k-th volume

ChimeraX does not create missing parents: adding #6.1 with no #6 raises NoParentError, so
ensure_parents makes empty container models for any missing parent first.

Where the outputs go: one input map gives one model, at `model_id` or wherever ChimeraX puts it.
Several input maps give submodels: `model_id` (or, without it, the lowest unused top-level number)
becomes the parent and the outputs are parent.1, parent.2, ... in input model-ID order.

The parsing has no ChimeraX dependency, so it can be tested with plain Python.
"""

import re

VERSION = 1


def parse_model_id(text):
    """'10', '#10' or '#10.2' -> (10,) / (10, 2).  Raises ValueError for anything else."""
    m = re.fullmatch(r'\s*#?(\d+(?:\.\d+)*)\s*', text)
    if not m:
        raise ValueError('"%s" is not a model ID (use e.g. 10, 10.2 or #10)' % text.strip())
    ids = tuple(int(i) for i in m.group(1).split('.'))
    if min(ids) < 1:
        raise ValueError('Model ID numbers start at 1')
    return ids


def used_model_ids(session):
    return {tuple(m.id) for m in session.models.list() if getattr(m, 'id', None)}


def plan_output_ids(count, model_id, used):
    """IDs for `count` output models; None for one means "let ChimeraX choose".
    count 1: [model_id] (or [None]).  count > 1: submodels of model_id, or of the lowest top-level
    number not in `used` when there is no model_id: parent.1 ... parent.count."""
    if count == 1:
        return [tuple(model_id) if model_id else None]
    if model_id:
        parent = tuple(model_id)
    else:
        k = 1
        while (k,) in used:
            k += 1
        parent = (k,)
    return [parent + (i,) for i in range(1, count + 1)]


def output_ids_for(session, count, model_id, command):
    """plan_output_ids for this session, refusing (before any work) if an ID is already taken."""
    ids = plan_output_ids(count, model_id, used_model_ids(session))
    check_model_ids_free(session, ids, command)
    return ids


def ensure_parents(session, model_id, command):
    """Create an empty container model for every missing parent of model_id (#6 for #6.1; #10
    and #10.2 for #10.2.1), shortest first, since ChimeraX raises NoParentError otherwise.
    Does nothing for None, a top-level ID, or parents that already exist."""
    if not model_id or len(model_id) < 2:
        return
    from chimerax.core.models import Model
    used = used_model_ids(session)
    for k in range(1, len(model_id)):
        parent_id = tuple(model_id[:k])
        if parent_id not in used:
            parent = Model('%s outputs' % command, session)
            parent.id = parent_id
            session.models.add([parent])
            used.add(parent_id)


def sorted_inputs(volumes, command):
    """The input maps as a list in model-ID order (so output k belongs to input k)."""
    from chimerax.core.errors import UserError
    if isinstance(volumes, (list, tuple)):
        found = list(volumes)
    else:
        found = [] if volumes is None else [volumes]
    if not found:
        raise UserError('%s: please specify a map' % command)
    return sorted(found, key=lambda v: tuple(v.id))


def id_text(model_id):
    return '#' + '.'.join(str(i) for i in model_id)


def check_model_ids_free(session, model_ids, command):
    """Raise a UserError if any of the (non-None) IDs is already taken, so a command can stop
    before doing any work rather than after."""
    from chimerax.core.errors import UserError
    wanted = [tuple(i) for i in model_ids if i is not None]
    if not wanted:
        return
    used = used_model_ids(session)
    for model_id in wanted:
        if model_id in used:
            raise UserError('%s: model %s already exists; close it or choose another modelId'
                            % (command, id_text(model_id)))


def model_id_arg():
    """The ChimeraX annotation for a modelId keyword: 10, #10, 10.2 or #10.2 (a tuple of ints).
    ChimeraX's own model-ID type may refuse the leading #, which `for each` output IDs have."""
    from chimerax.core.commands import Annotation, AnnotationError

    class ModelIdArg(Annotation):
        name = 'a model ID such as 10, 10.2 or #10'

        @staticmethod
        def parse(text, session):
            m = re.match(r'\s*#?\d+(?:\.\d+)*', text)
            if not m or (m.end() < len(text) and not text[m.end()].isspace()):
                raise AnnotationError('Expected a model ID such as 10, 10.2 or #10')
            try:
                return parse_model_id(m.group(0)), m.group(0), text[m.end():]
            except ValueError as error:
                raise AnnotationError(str(error))

    return ModelIdArg
