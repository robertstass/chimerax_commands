#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Cycle through top-level models with `next model` / `previous model`.

    cycle models list #3-8      # only cycle over these models (default: all top-level models)
    cycle models list           # back to cycling over everything
    cycle models fix #3         # keep these always shown while cycling (clear with: cycle models fix #0)

Both commands take any atom spec (or `sel`): the top-level model each atom/model belongs to is used.
Fixed models are a subset of the cycle list: a fixed model that is not in the list is not shown by this
script.  Each time next/previous model runs, any visible model outside the list is hidden
(with `hide #!N models`, so the model panel keeps the colour key).
The planning logic does not need ChimeraX, so it can be tested with plain Python.
"""

always_visible_model_ids = []      # `cycle models fix`
cycle_list_ids = []                # `cycle models list`; empty means every top-level model


# ---------------------------------------------------------------------------------------------
# Pure helpers (no ChimeraX)
# ---------------------------------------------------------------------------------------------

def top_level_ids(objects):
    """Sorted top-level model numbers for an Objects: its models, plus the structures of any atoms."""
    ids = set()
    for model in objects.models:
        if model.id:
            ids.add(model.id[0])
    for structure in objects.atoms.unique_structures:
        if structure.id:
            ids.add(structure.id[0])
    return sorted(ids)


def plan_cycle(top_ids, visible_ids, fixed_ids, list_ids, cycle_by):
    """Decide what to show/hide.

    top_ids: every top-level model number, in model order.   visible_ids: those currently shown.
    fixed_ids: always-shown models.   list_ids: models to cycle over (empty = all).
    Returns (show_id or None, hide_ids, always_ids, position) where position is 1-based within the cycle.
    """
    pool = [i for i in top_ids if not list_ids or i in list_ids]
    always = [i for i in pool if i in fixed_ids]                 # fixed models only count if in the list
    cycling = [i for i in pool if i not in always]
    if not cycling:
        return None, [], always, 0

    n = len(cycling)
    visible = [k for k, i in enumerate(cycling) if i in visible_ids]
    if len(visible) == n or not visible:
        index = 0
    elif cycle_by < 0:
        index = (visible[0] + cycle_by) % n
    else:
        index = (visible[-1] + cycle_by) % n
    return cycling[index], [cycling[k] for k in visible], always, index + 1


def outside_list_ids(top_ids, visible_ids, list_ids):
    """Visible top-level models that are not in the cycle list (always empty when no list is set)."""
    if not list_ids:
        return []
    return [i for i in top_ids if i in visible_ids and i not in list_ids]


# ---------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------

def _show(model):
    model._set_display(True)
    for child in model.child_models():
        child._set_display(True)


def cycle_models(session, cycle_by):
    top_models = {m.id[0]: m for m in session.models if len(m.id) == 1}
    top_ids = list(top_models)
    visible_ids = [i for i, m in top_models.items() if m.visible]

    show_id, hide_ids, always_ids, position = plan_cycle(
        top_ids, visible_ids, always_visible_model_ids, cycle_list_ids, cycle_by)

    if always_ids:
        session.logger.info("Always visible models (Remove with 'cycle models fix #0'): %s" % always_ids)
    if show_id is None:
        session.logger.warning("No models to cycle over (cycle list: %s)" % (cycle_list_ids or 'all'))
        return

    session.logger.status("Showing model #%s (%d of the cycle)" % (show_id, position), log=True)
    outside = outside_list_ids(top_ids, visible_ids, cycle_list_ids)
    if outside:
        # '#!N' (model only) with `hide ... models`, rather than `hide #N models`, keeps the model panel colour key
        from chimerax.core.commands import run
        from chimerax_custom_utils.spec_chunks import chunks      # a very long spec raises a RecursionError
        for part in chunks(outside):
            run(session, 'hide ' + ' | '.join('#!%s' % i for i in part) + ' models', log=False)
    for i in hide_ids:
        top_models[i]._set_display(False)
    _show(top_models[show_id])
    for i in always_ids:
        _show(top_models[i])


def next_model(session):
    cycle_models(session, 1)


def previous_model(session):
    cycle_models(session, -1)


def cycle_models_fix(session, models):
    global always_visible_model_ids
    always_visible_model_ids = top_level_ids(models)
    session.logger.info("Models set to always show (only while in the cycle list): %s" % always_visible_model_ids)


def cycle_models_list(session, models=None):
    global cycle_list_ids
    cycle_list_ids = top_level_ids(models) if models is not None else []
    if cycle_list_ids:
        session.logger.info("Cycling over models: %s" % cycle_list_ids)
    else:
        session.logger.info("Cycling over all top-level models")


def register_commands(logger):
    from chimerax.core.commands import CmdDesc, register, ObjectsArg

    register('next model', CmdDesc(synopsis='Show next model.'), next_model, logger=logger)
    register('previous model', CmdDesc(synopsis='Show previous model.'), previous_model, logger=logger)
    register('cycle models fix',
             CmdDesc(required=[('models', ObjectsArg)],
                     synopsis='Fix model/models to always show (if they are in the cycle list).'),
             cycle_models_fix, logger=logger)
    register('cycle models list',
             CmdDesc(optional=[('models', ObjectsArg)],
                     synopsis='Only cycle over these top-level models; no argument resets to all models.'),
             cycle_models_list, logger=logger)


def create_button_panel():
    from chimerax.core.commands import run
    from chimerax.buttonpanel import buttons

    button_panel_title = 'Model shortcuts'

    #Remove button panel if it exists already...
    bp = buttons._button_panel_with_title(session, button_panel_title)
    bp.tool_window.destroy()
    bp.tool_window.cleanup()
    session._button_panels = [bpanel for bpanel in buttons._button_panels(session) if bpanel is not bp]


    cmd = 'buttonpanel "%s" rows 2 columns 1' % button_panel_title
    run(session, cmd)
    cmd = 'buttonpanel "%s" add "Previous model" command "previous model"' % button_panel_title
    run(session, cmd)
    cmd = 'buttonpanel "%s" add "Next model" command "next model"' % button_panel_title
    run(session, cmd)


if 'session' in globals() and hasattr(session, 'logger'):
    register_commands(session.logger)

    from chimerax.ui.gui import UI
    if type(session.ui) == UI:
        # Comment out the below function to remove button panel
        create_button_panel()
    else:
        print('ChimeraX in --nogui mode.')
