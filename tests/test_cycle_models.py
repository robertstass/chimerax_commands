"""Offline (plain Python, no ChimeraX) checks for chimerax_cycle_models.py.
    python tests/test_cycle_models.py"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chimerax_cycle_models as cy


class M:
    def __init__(self, *id):
        self.id = id


class Structure(M):
    pass


class Atoms:
    def __init__(self, structures):
        self.unique_structures = structures


class Objects:
    def __init__(self, models=(), structures=()):
        self.models, self.atoms = list(models), Atoms(list(structures))


TOP = [1, 2, 3, 4, 5]


def step(visible, by=1, fixed=(), lst=()):
    show, hide, always, pos = cy.plan_cycle(TOP, visible, list(fixed), list(lst), by)
    return show, hide, always


def check_default_behaviour():                       # no list, no fixed: unchanged from before
    assert step([]) == (1, [], [])                   # nothing shown -> first
    assert step([1, 2, 3, 4, 5]) == (1, [1, 2, 3, 4, 5], [])      # everything shown -> first
    assert step([2])[0] == 3 and step([2], -1)[0] == 1
    assert step([5])[0] == 1 and step([1], -1)[0] == 5            # wraps
    assert step([2, 3])[0] == 4 and step([2, 3], -1)[0] == 1      # steps from the end / start of a visible block
    show, hide, always = step([3], fixed=[1])
    assert (show, hide, always) == (4, [3], [1])
    # fixed model 1 is excluded from the cycle: cycling set is 2,3,4,5
    assert step([5], fixed=[1])[0] == 2 and step([2], -1, fixed=[1])[0] == 5
    print('default behaviour ok')


def check_list():
    assert step([], lst=[2, 4])[0] == 2
    assert step([2], lst=[2, 4])[0] == 4 and step([4], lst=[2, 4])[0] == 2          # wraps within the list
    assert step([2], -1, lst=[2, 4])[0] == 4
    assert step([1, 3], lst=[2, 4])[0] == 2                                           # none of the list shown -> first
    show, hide, always = step([4, 1], lst=[2, 4])
    assert hide == [4] and 1 not in hide                                              # models outside the list untouched
    assert step([3], lst=[3]) [0] == 3                                                # single-model list
    print('list ok')


def check_fixed_subset_of_list():
    # fixed 1 is outside list [2,3,4]: never shown by us, never in the cycle
    show, hide, always = step([], fixed=[1], lst=[2, 3, 4])
    assert show == 2 and always == []
    # fixed 3 inside the list: always shown, excluded from the cycle
    show, hide, always = step([2], fixed=[3], lst=[2, 3, 4])
    assert show == 4 and hide == [2] and always == [3]
    assert step([4], fixed=[3], lst=[2, 3, 4])[0] == 2
    # everything in the list fixed: nothing to cycle
    assert cy.plan_cycle(TOP, [], [2, 3], [2, 3], 1) == (None, [], [2, 3], 0)
    print('fixed subset of list ok')


def check_outside_list():
    assert cy.outside_list_ids(TOP, [1, 2, 3], []) == []                      # no list: nothing is hidden
    assert cy.outside_list_ids(TOP, [1, 2, 3, 5], [2, 3]) == [1, 5]           # visible and outside the list
    assert cy.outside_list_ids(TOP, [2, 3], [2, 3]) == []
    assert cy.outside_list_ids(TOP, [], [2, 3]) == []                         # already hidden: no command needed
    print('outside list ok')


def check_top_level_ids():
    ids = cy.top_level_ids(Objects(models=[M(3), M(1, 2), M(1)], structures=[Structure(5, ), Structure(2, 1)]))
    assert ids == [1, 2, 3, 5], ids                  # submodels and atom structures map to their top-level model
    assert cy.top_level_ids(Objects()) == []
    print('top level ids ok')


def check_hide_is_chunked():
    """Hiding very many models outside the list must not use one huge spec (RecursionError in ChimeraX)."""
    from chimerax_custom_utils import spec_chunks
    assert spec_chunks.chunks([]) == [] and spec_chunks.chunks([1, 2, 3], 2) == [[1, 2], [3]]
    assert spec_chunks.chunks(range(5), 5) == [[0, 1, 2, 3, 4]]

    class Model(M):
        def __init__(self, i, visible):
            super().__init__(i)
            self.visible = visible

        def _set_display(self, on):
            self.visible = on

        def child_models(self):
            return []

    commands = []

    def fake_run(session, command, log=True):
        assert command.count('#') <= 40, 'command too long: %d models' % command.count('#')
        commands.append(command)
        for term in command[len('hide '):-len(' models')].split(' | '):
            session.by_id[int(term.strip('#!'))].visible = False

    class Logger:
        def info(self, text): pass
        def warning(self, text): pass
        def status(self, text, log=False): pass

    n = 300
    models = [Model(i, True) for i in range(1, n + 1)]
    session = types.SimpleNamespace(models=models, logger=Logger(), by_id={m.id[0]: m for m in models})
    commands_mod = types.ModuleType('chimerax.core.commands')
    commands_mod.run = fake_run
    saved = {k: sys.modules.get(k) for k in ('chimerax', 'chimerax.core', 'chimerax.core.commands')}
    sys.modules.update({'chimerax': types.ModuleType('chimerax'), 'chimerax.core': types.ModuleType('chimerax.core'),
                        'chimerax.core.commands': commands_mod})
    old_max, old_list, old_fixed = spec_chunks.MAX_MODELS_PER_COMMAND, cy.cycle_list_ids, cy.always_visible_model_ids
    spec_chunks.MAX_MODELS_PER_COMMAND = 40
    try:
        cy.cycle_list_ids, cy.always_visible_model_ids = [1, 2, 3], []
        cy.cycle_models(session, 1)                                  # 297 visible models outside the list
        assert len(commands) == 8, len(commands)                     # 297 / 40, rounded up
        assert [m.id[0] for m in models if m.visible] == [1], [m.id[0] for m in models if m.visible]
    finally:
        spec_chunks.MAX_MODELS_PER_COMMAND, cy.cycle_list_ids, cy.always_visible_model_ids = old_max, old_list, old_fixed
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    print('chunked hide ok')


if __name__ == '__main__':
    check_default_behaviour()
    check_list()
    check_fixed_subset_of_list()
    check_outside_list()
    check_top_level_ids()
    check_hide_is_chunked()
