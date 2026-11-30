from pathlib import Path
import runpy
import sys

args = sys.argv[sys.argv.index('--') + 1:]
frames = []
for chunk in args:
    first, last = (int(x) for x in chunk.split('-', 1))
    frames.extend(range(first, last))

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
sys.argv = ['studio.py', '--frames', ','.join(map(str, sorted(set(frames)))), '--out', str(root / 'frames')]
runpy.run_path(str(root / 'studio.py'), run_name='__main__')
