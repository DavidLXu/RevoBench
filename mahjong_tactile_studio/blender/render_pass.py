"""Call the Blender renderer on a finite span; completed frames support resuming."""
from pathlib import Path
import os,subprocess,sys
p=Path(__file__).resolve().parent
frames=sorted(set(i for chunk in sys.argv[1:] for i in range(*map(int,chunk.split('-')))))
cmd=[sys.executable,'-u',str(p/'studio.py'),'--frames',','.join(map(str,frames)),'--out',str(p/'frames')]
subprocess.run(cmd,check=True)
