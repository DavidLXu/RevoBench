from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['join']
sys.argv = ['edit.py'] + args
runpy.run_path(str(root / 'edit.py'), run_name='__main__')
