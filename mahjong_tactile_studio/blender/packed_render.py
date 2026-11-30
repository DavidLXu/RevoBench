import os,sys,time
from pathlib import Path
import bpy
base=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(base/'RevoTron_Mahjong_Studio.blend'))
scene=bpy.context.scene
scene.cycles.device='CPU'
scene.render.threads_mode='FIXED'
scene.render.threads=int(os.environ.get('FILM_THREADS','16'))
scene.render.use_persistent_data=True
dest=base/'frames';dest.mkdir(exist_ok=True)
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    f=dest/f'{i:04}.jpg'
    if f.exists():continue
    ts=time.monotonic();scene.frame_set(i+1);scene.render.filepath=str(f)
    bpy.ops.render.render(write_still=True)
    print('FRAME',i,round(time.monotonic()-ts,2),flush=True)
