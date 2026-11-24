"""Run every plain-Python test in tests/ and summarise.

    python run_tests.py                 run all of them
    python run_tests.py for_each mask   only tests whose file name contains one of these words
    python run_tests.py -v              also show the output of passing tests
    python run_tests.py -x              stop at the first failure
    python run_tests.py -l              just list the tests that would run

Each test file runs in its own Python process (some stand in for ChimeraX by faking modules, so
they must not share one), from the repository root.  The output of a failing test is always shown.
The exit status is 0 if everything passed, 1 if anything failed, 2 if nothing matched.
Tests that need a real ChimeraX (listed in NEEDS_CHIMERAX) are skipped.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(ROOT, 'tests')
NEEDS_CHIMERAX = {'test_auto_focus_examples.py'}      # run with: ChimeraX --script tests/<name>


def find_tests(words):
    names = sorted(n for n in os.listdir(TESTS)
                   if n.startswith('test_') and n.endswith('.py') and n not in NEEDS_CHIMERAX)
    if words:
        names = [n for n in names if any(w.lower() in n.lower() for w in words)]
    return names


def run_one(name, timeout):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    start = time.time()
    try:
        done = subprocess.run([sys.executable, os.path.join('tests', name)], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding='utf-8', errors='replace', timeout=timeout)
        output, ok = done.stdout, done.returncode == 0
    except subprocess.TimeoutExpired as e:
        output = (e.stdout or '') if isinstance(e.stdout, str) else ''
        output += '\nTIMED OUT after %d s' % timeout
        ok = False
    return ok, output, time.time() - start


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the plain-Python tests in tests/.')
    parser.add_argument('words', nargs='*', help='only run tests whose file name contains one of these')
    parser.add_argument('-v', '--verbose', action='store_true', help='show output of passing tests too')
    parser.add_argument('-x', '--failfast', action='store_true', help='stop at the first failure')
    parser.add_argument('-l', '--list', action='store_true', help='list the tests and exit')
    parser.add_argument('--timeout', type=int, default=600, help='seconds allowed per test file (default 600)')
    args = parser.parse_args(argv)

    names = find_tests(args.words)
    if not names:
        print('No tests matched %s in %s' % (args.words or '(anything)', TESTS))
        return 2
    if args.list:
        print('\n'.join(names))
        return 0

    results = []
    for name in names:
        ok, output, seconds = run_one(name, args.timeout)
        results.append((name, ok, seconds))
        print('%-4s %-34s %6.1f s' % ('PASS' if ok else 'FAIL', name, seconds))
        if output.strip() and (args.verbose or not ok):
            print('\n'.join('     | ' + line for line in output.rstrip().splitlines()))
        if not ok and args.failfast:
            break
    failed = [n for n, ok, _ in results if not ok]
    skipped = len(names) - len(results)
    print('\n%d passed, %d failed%s (%.1f s total)' % (
        len(results) - len(failed), len(failed),
        ', %d not run' % skipped if skipped else '', sum(s for _, _, s in results)))
    if failed:
        print('Failed: ' + ', '.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
