"""Encode shot-aligned segments and the camera edit with its synchronized contact foley."""
import os,sys,subprocess,json
from pathlib import Path
p=Path(__file__).resolve().parent
ffmpeg=os.environ.get('FFMPEG','ffmpeg')
shots=[(0,84),(84,182),(182,270),(270,335),(335,426),(426,516),(516,637),(637,720)]
out=p/'shots';out.mkdir(exist_ok=True)
def cmd(args):
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y',*map(str,args)],check=True)
def encode(i):
    first,last=shots[i]
    for j in range(first,last):
        f=p/'frames'/f'{j:04}.jpg'
        if not f.exists() or f.stat().st_size<4096:raise RuntimeError(f'Incomplete input {f}')
    tmp=out/f'shot{i}.tmp.mp4'
    cmd(['-framerate',24,'-start_number',first,'-i',p/'frames/%04d.jpg','-frames:v',last-first,
         '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
         '-c:v','libx264','-preset','medium','-crf',17,'-threads',4,'-g',48,'-fps_mode','cfr',
         '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',tmp])
    tmp.replace(out/f'shot{i}.mp4')
if sys.argv[1]=='join':
    listing=out/'edit.ffconcat';listing.write_text('ffconcat version 1.0\n'+''.join(f"file 'shot{i}.mp4'\n" for i in range(8)))
    cmd(['-f','concat','-safe',0,'-i',listing,'-i',p/'contact_foley.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-metadata','title=RevoTron | Mahjong',p/'RevoTron_Mahjong_30s.mp4'])
else:
    for i in map(int,sys.argv[1:]):encode(i)
