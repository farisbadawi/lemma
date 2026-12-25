"""Runs every "Write the code" solution against its own tests, and confirms that no starter already passes.
Needs NumPy: python3 scripts/check-code.py"""
import pathlib, re, sys, io, contextlib

src = (pathlib.Path(__file__).parent.parent / 'src/content/code.ts').read_text()
harness = re.search(r"export const HARNESS = py`\n(.*?)`", src, re.S).group(1)
tasks = re.findall(r"^  '?([a-z-]+)'?: \{\n    title:.*?starter: py`\n(.*?)`,\n    tests: py`\n(.*?)`,\n    solution: py`\n(.*?)`,", src, re.S | re.M)
bad = 0
def run(code, tests):
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, ns)
        exec(harness, ns)
        try:
            exec(tests, ns)
        except Exception as e:
            ns['_results'].append(['crashed: ' + repr(e), False, '', ''])
    return ns['_results']
for name, starter, tests, solution in tasks:
    s, f = run(solution, tests), run(starter, tests)
    ok = all(r[1] for r in s) and not all(r[1] for r in f)
    bad += not ok
    print('ok  ' if ok else 'FAIL', name, f'{len(s)} tests', '' if ok else [r for r in s if not r[1]] or 'starter passes')
print(len(tasks), 'tasks,', bad, 'failing')
sys.exit(bool(bad))
