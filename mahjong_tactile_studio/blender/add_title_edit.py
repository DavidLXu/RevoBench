import bpy
from pathlib import Path
root=Path(__file__).resolve().parent
blend=root/'RevoTron_Mahjong_Edit.blend'
bpy.ops.wm.open_mainfile(filepath=str(blend))
scene=bpy.data.scenes['02 | Picture and sound']
seq=scene.sequence_editor
for strip in list(seq.strips):
    if strip.name == 'RevoBench title':
        seq.strips.remove(strip)
title=seq.strips.new_effect(name='RevoBench title', type='TEXT', channel=3, frame_start=649, length=72)
title.text='RevoBench'
title.font_size=64
title.location=(0.5,0.18)
title.color=(0.96,0.99,1.0,0.0)
title.use_shadow=True
title.shadow_color=(0.0,0.0,0.0,0.55)
title.shadow_blur=0.2
title.color[3]=0.0
title.keyframe_insert(data_path='color', index=3, frame=649)
title.color[3]=0.96
title.keyframe_insert(data_path='color', index=3, frame=673)
title.keyframe_insert(data_path='color', index=3, frame=721)
bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
bpy.ops.wm.open_mainfile(filepath=str(blend))
scene=bpy.data.scenes['02 | Picture and sound']
assert 'RevoBench title' in scene.sequence_editor.strips
print('Editable title strip verified')
