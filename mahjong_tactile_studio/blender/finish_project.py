"""Add the 30-second audio edit while keeping the animated camera scene editable."""
import bpy
from pathlib import Path
p=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(p/'RevoTron_Mahjong_Studio.blend'))
picture=bpy.context.scene;picture.name='01 | Cameras and materials'
cut=bpy.data.scenes.new('02 | Picture and sound')
cut.render.fps=24;cut.frame_end=720;cut.render.resolution_x=1280;cut.render.resolution_y=720;cut.render.resolution_percentage=100
seq=cut.sequence_editor_create()
strip=seq.strips.new_scene('Measured four-seat draw',picture,1,1);strip.scene_camera=picture.camera
strip=seq.strips.new_sound('Contact foley',str(p/'contact_foley.wav'),2,1)
strip.sound.pack()
cut.render.filepath='//RevoTron_Mahjong'
cut.view_settings.view_transform=picture.view_settings.view_transform;cut.view_settings.look=picture.view_settings.look;cut.view_settings.exposure=picture.view_settings.exposure
bpy.context.preferences.filepaths.save_version=0
dest=p/'RevoTron_Mahjong_Edit.blend';bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)
bpy.ops.wm.open_mainfile(filepath=str(dest))
cut=bpy.data.scenes['02 | Picture and sound']
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)
assert cut.sequence_editor.strips['Contact foley'].sound.packed_file and len(cut.sequence_editor.strips)==2
assert sum(1 for im in bpy.data.images if im.packed_file)>=8
print('Embedded foley and original MT textures verified.')
