"""Render the recorded scene without modifying any measured rigid-body pose."""
from pathlib import Path
import json,os,sys,time
import bpy
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from timeline import ROOT, RUN, camera, bodies, tiles, links, paths, FPS
sys.path.insert(0,str(ROOT.parents[1]/'tools'))
import demo_mahjong_draw as demo
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
def override(m, **settings):
    b=m.node_tree.nodes.get('Principled BSDF')
    for name,val in settings.items(): b.inputs[name].default_value=val
def mat(name,color,rough=.4,metal=0,coat=0):
    m=bpy.data.materials.new(name);m.use_nodes=True
    override(m,**{'Base Color':(*color,1),'Roughness':rough,'Metallic':metal,'Coat Weight':coat,'Coat Roughness':.14})
    return m
def noise(m,scale,distance,strength):
    nt=m.node_tree; b=nt.nodes.get('Principled BSDF')
    n=nt.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=2
    tex=nt.nodes.new('ShaderNodeTexCoord');nt.links.new(tex.outputs['Object'],n.inputs['Vector'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Distance'].default_value=distance;bump.inputs['Strength'].default_value=strength
    nt.links.new(n.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],b.inputs['Normal'])
folder=ROOT/'mesh'; info=json.loads((folder/'scene.json').read_text());mats={}
for name,spec in info['materials'].items():
    c=spec.get('diffuseColor',[.3,.35,.36]);rough=spec.get('roughness',.45);metal=spec.get('metallic',0)
    m=mat(name,c,rough,metal);mats[name]=m
    if spec.get('texture'):
        img=bpy.data.images.load(str(folder/spec['texture']),check_existing=True)
        tex=m.node_tree.nodes.new('ShaderNodeTexImage');tex.image=img;m.node_tree.links.new(tex.outputs['Color'],m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
    if 'silver_10077' in name: override(m,**{'Base Color':(.60,.66,.70,1),'Metallic':.54,'Roughness':.29,'Coat Weight':.21})
    if 'black_pc' in name:override(m,**{'Base Color':(.009,.017,.023,1),'Roughness':.27,'Coat Weight':.38})
    if 'display_white' in name:override(m,**{'Emission Color':(.73,.89,1,1),'Emission Strength':.6})
mats.update(CamelFelt=mat('Pool green | wool',(.012,.078,.057),.89),MatteBlackRim=mat('Graphite edge',(.025,.036,.041),.29,.45,.22),WalnutApron=mat('Smoked walnut',(.14,.059,.028),.37,.06,.16),RoomFloor=mat('Midnight studio',(.033,.049,.056),.52,.08),ConsoleChrome=mat('Brushed nickel',(.50,.53,.49),.23,.85),ConsoleDark=mat('Console enamel',(.015,.022,.024),.26,.32,.35))
noise(mats['CamelFelt'],1800,.00010,.18);override(mats['CamelFelt'],**{'Sheen Weight':.07})
# Dyed felt has fine diffuse variation. Use physical metres across the entire table.
felt=mats['CamelFelt'];nodes=felt.node_tree.nodes;edges=felt.node_tree.links
fiber=nodes.new('ShaderNodeTexNoise');fiber.inputs['Scale'].default_value=940;fiber.inputs['Detail'].default_value=1.8
coord=nodes.new('ShaderNodeTexCoord');edges.new(coord.outputs['Object'],fiber.inputs['Vector'])
ramp=nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.009,.057,.041,1);ramp.color_ramp.elements[1].color=(.023,.103,.077,1)
edges.new(fiber.outputs['Fac'],ramp.inputs[0]);edges.new(ramp.outputs[0],nodes.get('Principled BSDF').inputs['Base Color'])
wood=mats['WalnutApron']; nt=wood.node_tree;tex=nt.nodes.new('ShaderNodeTexCoord');grain=nt.nodes.new('ShaderNodeVectorMath');grain.operation='MULTIPLY';grain.inputs[1].default_value=(10,13,170)
nt.links.new(tex.outputs['Object'],grain.inputs[0]);wnoise=nt.nodes.new('ShaderNodeTexNoise');nt.links.new(grain.outputs[0],wnoise.inputs[0])
tint=nt.nodes.new('ShaderNodeValToRGB');tint.color_ramp.elements[0].color=(.051,.020,.009,1);tint.color_ramp.elements[1].color=(.171,.073,.031,1)
nt.links.new(wnoise.outputs['Fac'],tint.inputs[0]);nt.links.new(tint.outputs[0],nt.nodes.get('Principled BSDF').inputs['Base Color'])
blue=mat('Lagoon lacquer',(.008,.115,.175),.225,.08,.48);ivory=mat('Warm ivory resin',(.88,.81,.64),.25,.01,.34)
inks=[mat('Vermilion',(.48,.028,.017),.32),mat('Jade ink',(.014,.173,.074),.32),mat('Lapis ink',(.013,.063,.21),.32)]
def meshdata(name,parts,smooth=False):
    vs=[];ids=[];ns=[];uv=[];mis=[];materials=[];voff=0;has_uv=False
    for vert,ind,count,matr,tex in parts:
        if matr not in materials:materials.append(matr)
        vs.append(vert);ids.append(np.asarray(ind,dtype='i')+voff);ns.append(count);voff+=len(vert)
        mis.append(np.full(len(count),materials.index(matr),dtype='i'))
        uv.append(tex if tex is not None else np.zeros((len(ind),2),'f'));has_uv=has_uv or tex is not None
    v=np.ascontiguousarray(np.vstack(vs),dtype='f');idx=np.ascontiguousarray(np.concatenate(ids),dtype='i')
    n=np.ascontiguousarray(np.concatenate(ns),dtype='i')
    m=bpy.data.meshes.new(name);m.vertices.add(len(v));m.vertices.foreach_set('co',v.ravel())
    m.loops.add(len(idx));m.loops.foreach_set('vertex_index',idx);m.polygons.add(len(n))
    m.polygons.foreach_set('loop_start',np.r_[0,np.cumsum(n[:-1])].astype('i'))
    for item in materials:m.materials.append(item)
    m.polygons.foreach_set('material_index',np.concatenate(mis))
    if smooth:m.polygons.foreach_set('use_smooth',np.ones(len(n),dtype=bool))
    if has_uv:m.uv_layers.new().data.foreach_set('uv',np.vstack(uv).astype('f').ravel())
    m.update(calc_edges=True);return m
def obj(name,data):
    o=bpy.data.objects.new(name,data);sc.collection.objects.link(o);return o
groups={}
for item in info['parts']:
    a=np.load(folder/item['file']);mid=item['body'];key=mid if mid>=0 else item['name']
    groups.setdefault(key,[]).append((a['xyz'],a['idx'],a['n'],mats[item['mat']],a['uv'] if 'uv' in a else None))
robots=[]
for key,parts in groups.items():
    m=meshdata(str(key),parts,isinstance(key,int))
    if isinstance(key,int):
        for k in range(4):robots.append((obj(f'Seat{k}_{links[key]}',m),k,key))
    else:
        p=obj(key,m)
        if key.endswith('Rim') or key=='FeltTop' or key=='Apron':
            bevel=p.modifiers.new('Edge catchlight','BEVEL');bevel.width=.0014;bevel.segments=3
            p.modifiers.new('Flat broad faces','WEIGHTED_NORMAL')
# A seamless cyclorama lets oblique lenses see the same studio floor into the horizon.
v=[];faces=[];rings=[(4.5,-.003),(5.1,.040),(5.55,.22),(5.9,.56),(6.12,1.02),(6.20,1.6),(6.2,9.)]
for rad,height in rings:
    for j in range(128):
        theta=j*2*np.pi/128;v.append((rad*np.cos(theta),rad*np.sin(theta),height))
for j in range(len(rings)-1):
    for i in range(128):faces.append([j*128+i,(j+1)*128+i,(j+1)*128+(i+1)%128,j*128+(i+1)%128])
cyc=bpy.data.meshes.new('Seamless sweep');cyc.from_pydata(v,[],faces);cyc.materials.append(mats['RoomFloor'])
for poly in cyc.polygons:poly.use_smooth=True
obj('Backdrop',cyc)
tilemeshes=[]
for i in range(9):
    parts=[]
    for thickness,z,material in [(demo.TILE_H*.36,demo.TILE_H*.32,blue),(demo.TILE_H*.66,-demo.TILE_H*.17,ivory)]:
        v,n,ix=demo._chamfered_box_mesh(demo.TILE_W,demo.TILE_L,thickness,bevel=.0015,z_offset=z)
        parts.append((v,ix,n,material,None))
    v,n,ix=demo.dot_face_mesh(i);parts.append((v,ix,n,inks[i%3],None));tilemeshes.append(meshdata(f'Pips{i+1}',parts))
order={p:i for i,p in enumerate(sorted(paths))}
tileobs=[obj(str(p).split('/')[-1],tilemeshes[order[p]%9]) for p in paths]
def point(o,aim):o.rotation_euler=(Vector(aim)-o.location).to_track_quat('-Z','Y').to_euler()
def light(name,pos,aim,energy,color,size,size_y):
    l=bpy.data.lights.new(name,'AREA');l.energy=energy;l.color=color;l.shape='RECTANGLE';l.size=size;l.size_y=size_y
    o=obj(name,l);o.location=pos;point(o,aim)
light('Pearl key',(-1.35,-1.15,3.0),(0,0,.90),190,(1,.88,.72),1.5,.85)
light('Cool edge',(1.25,1.45,2.15),(0,0,.95),190,(.63,.83,1),1.30,.45)
light('Long silk',(1.03,-1.25,1.91),(0,0,.90),68,(.85,.96,1),1.28,.20)
light('Amber strip',(-1.2,1.3,1.75),(0,0,.98),82,(1,.67,.39),.36,1.10)
light('Ceiling',(0,.10,3.35),(0,0,.75),93,(.86,.93,1),1.5,1.25)
sc.world=bpy.data.worlds.new('Midnight neutral fill');sc.world.use_nodes=True
bg=sc.world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.23,.29,.34,1);bg.inputs[1].default_value=.32
cam=obj('Camera',bpy.data.cameras.new('Camera'));sc.camera=cam;cam.data.clip_start=.012;cam.data.clip_end=45
cam.data.sensor_width=36;sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=-.38
sc.render.engine='CYCLES';cycles=sc.cycles
pref=bpy.context.preferences.addons['cycles'].preferences
kind=os.environ.get('FILM_DEVICE','METAL');gpu=False
if kind!='CPU':
    pref.compute_device_type=kind;pref.refresh_devices()
    for d in pref.devices:d.use=(d.type==kind);gpu|=d.use
cycles.device='GPU' if gpu else 'CPU'
cycles.samples=int(os.environ.get('FILM_SAMPLES','12'));cycles.use_denoising=True;cycles.max_bounces=4;cycles.diffuse_bounces=2;cycles.glossy_bounces=3
sc.render.use_persistent_data=True;sc.render.threads_mode='FIXED';sc.render.threads=int(os.environ.get('FILM_THREADS','8'))
sc.render.resolution_x=int(os.environ.get('FILM_WIDTH',1280));sc.render.resolution_y=sc.render.resolution_x*9//16;sc.render.resolution_percentage=100
sc.render.image_settings.file_format='JPEG';sc.render.image_settings.quality=95
sc.render.fps=FPS
for ob,*_ in robots:ob.rotation_mode='QUATERNION'
for ob in tileobs:ob.rotation_mode='QUATERNION'
def pose(ob,p):
    ob.location=p[:3];ob.rotation_quaternion=(p[6],p[3],p[4],p[5])
def update(frame):
    t,eye,aim,lens,name,ev=camera(frame)
    for ob,k,ln in robots:pose(ob,bodies[t,k,ln])
    for ob,p in zip(tileobs,tiles[t]):pose(ob,p)
    cam.location=eye;point(cam,aim);cam.data.lens=lens
    cam.data.dof.use_dof=name in ('rub','lower','line')
    cam.data.dof.focus_distance=np.linalg.norm(eye-aim);cam.data.dof.aperture_fstop=13.0
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--frames',required=True);parser.add_argument('--out',required=True)
    a=parser.parse_args()
    dest=Path(a.out);dest.mkdir(exist_ok=True,parents=True)
    print('device',kind,gpu,'resolution',sc.render.resolution_x,'samples',cycles.samples,flush=True)
    for f in map(int,a.frames.split(',')):
        path=dest/f'{f:04}.jpg'
        if path.is_file():continue
        ts=time.monotonic();update(f);sc.render.filepath=str(path.resolve());bpy.ops.render.render(write_still=True)
        print('FRAME',f,round(time.monotonic()-ts,2),flush=True)
if __name__=='__main__':main()
