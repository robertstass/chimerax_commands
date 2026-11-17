"""Run the public-data auto-focus examples inside ChimeraX.

Example (Windows PowerShell):
    cd D:/focus_testing
    ChimeraX --script C:/path/to/repo/tests/test_auto_focus_examples.py

Edit the CASES filenames below as needed. The example map/mask data are NOT
included in the command repository. Mesh and shape command defaults are used
except symmetry; output controls are separate test-runner switches.

The script runs sequentially, closes each case to avoid exhausting memory,
and logs a CSV summary for comparing area uniformity and panel counts.
"""

from pathlib import Path
import csv
import sys
import traceback

# ======================= EDIT THIS SECTION ================================
# Folder containing your DOWNLOADED test files, kept outside the repository.
TEST_ROOT = Path.cwd().resolve()
DATA_ROOT = TEST_ROOT / "test_maps"

# All generated files go outside test_maps, under the launch directory.
OUTPUT_ROOT = TEST_ROOT / "test_results"

# When False: use the default create command (no MRC files saved).
# When True: add 'saveMasks true', and place per-shape output pairs in OUTPUT_ROOT.
SAVE_MASKS = False

# When True, `focus mask create` (the slow, memory-heavy volume creation) runs
# only for the last enabled case. Earlier cases still run `auto focus masks`
# (mesh, vertex analysis and shapes) and are reported as usual.
VOLUMES_LAST_CASE_ONLY = True

# If true, keep ONLY the last case's input and shapes in the ChimeraX session.
LEAVE_LAST_CASE_OPEN = True

# If true keep all the models in the ChimeraX session.
LEAVE_ALL_OPEN = True

# Load command scripts explicitly, allowing `--script` to run independently
# of startup preferences. Point at the repository containing both scripts.
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent     # this file lives in <repo>/tests
LOAD_COMMAND_SCRIPTS = True

# Edit relative paths, enable/disable entries, or add more cases. Use the
# mask variant you want to test. Each CASE is independent of the others.
CASES = [
    dict(name='SARS-CoV-2 Spike 1 RBD up',
         map='emd_21375.map', mask='emd_21375.map_mask.mrc', sym='C1', enabled=True),
    dict(name='SARS-CoV-2 Spike 3 RBD down',
         map='emd_50263.map', mask='emd_50263.map_mask.mrc', sym='C3', enabled=True),
    dict(name='Measles F protein',
         map='emd_42595.map', mask='emd_42595_msk_1.map', sym='C3', enabled=True),
    dict(name='EBV gB prefusion',
         map='emd_70288.map', mask='emd_70288_msk_1.map', sym='C3', enabled=True),
    dict(name='EBV gB postfusion with Fab',
         map='emd_39670.map', mask='emd_39670.map_mask.mrc', sym='C3', enabled=True),
    dict(name='EBV gB postfusion no Fab',
         map='emd_39670.map', mask='emd_39670.map_mask_nofab_soft.mrc',
         sym='C3', enabled=True),
]
# ==========================================================================


def _quote(path):
    return '"' + str(path).replace('\\', '\\\\').replace('"', '\\"') + '"'


def _model_id(model):
    return '#' + model.id_string


def _new_model_with(session, previous, attribute):
    candidates = [m for m in session.models.list()
                  if id(m) not in previous and hasattr(m, attribute)]
    if len(candidates) != 1:
        raise RuntimeError('Expected one new %s model; found %d' % (attribute, len(candidates)))
    return candidates[0]


def _opened_map(session, before, run, path):
    from chimerax.map import Volume
    run(session, 'open ' + _quote(path))
    candidates = [m for m in session.models.list()
                  if id(m) not in before and isinstance(m, Volume)]
    if len(candidates) != 1:
        raise RuntimeError('Expected one opened volume for %s; found %d' % (path, len(candidates)))
    return candidates[0]


def run_examples(session):
    from chimerax.core.commands import run

    if not DATA_ROOT.is_dir():
        raise FileNotFoundError("Expected test_maps under launch directory: %s" % DATA_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    session.logger.info("Test root: %s; maps: %s; outputs: %s" % (TEST_ROOT, DATA_ROOT, OUTPUT_ROOT))
    if LOAD_COMMAND_SCRIPTS:
        # Ensure relative `chimerax_custom_utils` package can be imported.
        repo = str(REPOSITORY_ROOT)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        for name in ('chimerax_auto_focus_masks.py', 'chimerax_focus_mask_create.py'):
            path = REPOSITORY_ROOT / name
            if not path.is_file():
                raise FileNotFoundError('Command script missing: %s' % path)
            run(session, 'open ' + _quote(path))

    active_cases = [c for c in CASES if c.get('enabled', True)]
    report = []
    switch_commands = []      # (case title, command) to flip the display between cases
    for index, case in enumerate(active_cases, 1):
        title = case['name']
        map_path = DATA_ROOT / case['map']
        mask_path = DATA_ROOT / case['mask']
        row = dict(name=title, map=str(map_path), mask=str(mask_path),
                   symmetry=case['sym'], triangles='', panel_cv_pct='',
                   shape_count='', status='', error='')
        start_models = list(session.models.list())
        try:
            if not map_path.is_file() or not mask_path.is_file():
                missing = [str(p) for p in (map_path, mask_path) if not p.is_file()]
                raise FileNotFoundError('Missing test file(s): ' + ', '.join(missing))
            session.logger.info('=== Auto focus case %d/%d: %s ===' %
                                (index, len(active_cases), title))
            present = {id(m) for m in session.models.list()}
            density = _opened_map(session, present, run, map_path)
            present = {id(m) for m in session.models.list()}
            mask = _opened_map(session, present, run, mask_path)
            # Do not pass geometry options other than the known case symmetry.
            present = {id(m) for m in session.models.list()}
            run(session, 'auto focus masks %s symmetry %s' % (_model_id(mask), case['sym']))
            mesh = _new_model_with(session, present, 'auto_focus_result')
            shapes = _new_model_with(session, present, 'auto_focus_shapes_mesh')
            result = mesh.auto_focus_result
            count = sum(hasattr(m, 'auto_focus_shape_radii')
                        for m in session.models.list()
                        if getattr(m, 'id', ())[:len(shapes.id)] == shapes.id)
            row['triangles'] = len(result.faces)
            row['panel_cv_pct'] = round(float(result.area_cv_after) * 100, 3)
            row['shape_count'] = count
            if LEAVE_ALL_OPEN or (index == len(active_cases) and LEAVE_LAST_CASE_OPEN):
                switch_commands.append((title, 'hide all; show %s models; volume %s level 0.5; trans %s 70; '
                                        'show %s; show %s; show %s;' % (
                                            _model_id(density), _model_id(mask), _model_id(mask),
                                            _model_id(mask), _model_id(mesh), _model_id(shapes))))
            if VOLUMES_LAST_CASE_ONLY and index != len(active_cases):
                row['status'] = 'PASS'
                session.logger.info('PASS (volume creation skipped): %s; triangles=%s; CV=%s%%; shapes=%s' %
                                    (title, row['triangles'], row['panel_cv_pct'], count))
                continue
            create_command = 'focus mask create %s shapes %s' % (
                _model_id(mask), _model_id(shapes))
            # Keep only the last generated volume per case to avoid retaining
            # dozens of 400^3 arrays. This is a test-runner memory override;
            # geometry/softening settings remain at command defaults.
            create_command += ' keepOneModel true'
            if SAVE_MASKS:
                # Requested only when evaluating saved MRC files.
                case_root = OUTPUT_ROOT / ('%02d_' % index + case['name'].lower().replace(' ', '_'))
                create_command += ' saveMasks true fileRoot %s' % _quote(case_root)
            run(session, create_command)
            row['status'] = 'PASS'
            session.logger.info('PASS: %s; triangles=%s; CV=%s%%; shapes=%s' %
                                (title, row['triangles'], row['panel_cv_pct'], count))
        except Exception as e:
            row['status'] = 'FAIL'
            row['error'] = '%s: %s' % (type(e).__name__, e)
            session.logger.error('FAIL %s: %s\n%s' % (title, e, traceback.format_exc()))
        finally:
            report.append(row)
            if not LEAVE_ALL_OPEN:
                is_last = index == len(active_cases)
                if not (is_last and LEAVE_LAST_CASE_OPEN):
                    original_ids = {id(m) for m in start_models}
                    created = [m for m in session.models.list() if id(m) not in original_ids]
                    # Close only parent-most models, so children are closed with them.
                    ids = {id(m) for m in created}
                    roots = [m for m in created
                             if getattr(m, 'parent', None) is None or id(m.parent) not in ids]
                    if roots:
                        session.models.close(roots)

    if switch_commands:
        session.logger.info('Commands to switch the display between cases (copy into the command line):')
        for title, command in switch_commands:
            session.logger.info('%s:' % title)
            session.logger.info(command)

    csv_path = OUTPUT_ROOT / 'auto_focus_examples_summary.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'map', 'mask', 'symmetry',
                                                'triangles', 'panel_cv_pct',
                                                'shape_count', 'status', 'error'])
        writer.writeheader()
        writer.writerows(report)
    session.logger.info('Auto focus test summary: %s' % csv_path)
    session.logger.status('%d passed / %d cases; report %s' %
                          (sum(r['status'] == 'PASS' for r in report), len(report), csv_path),
                          log=True)
    return report


# ChimeraX `--script` supplies the active session as a global.
if 'session' not in globals():
    raise RuntimeError('Run this script using ChimeraX --script, not standard Python')
run_examples(session)
