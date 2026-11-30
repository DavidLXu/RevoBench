from pathlib import Path
import runpy
import sys
import bpy

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
runpy.run_path(str(root / 'studio.py'), run_name='studio_setup')
bpy.ops.wm.save_as_mainfile(filepath=str(root / 'RevoTron_Mahjong_Studio.blend'))
print('SAVED', root / 'RevoTron_Mahjong_Studio.blend')
