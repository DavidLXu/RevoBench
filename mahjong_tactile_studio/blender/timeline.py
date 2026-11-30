from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
RUN=ROOT.parent/'mahjong_draw_run'
z=np.load(RUN/'replay.npz')
bodies=z['bodies'];tiles=z['tiles'];links=z['body_names'].tolist();paths=z['tile_paths'].tolist();events=z['events']
targets=[paths.index(p) for p in json.loads((RUN/'manifest.json').read_text())['specified_draw_order']]
FPS=24
# Shot length, source turn and local physics frames (60 Hz), chronological.
shots=[('orbit',84,0,0,190),('rub',98,0,191,427),('turn',88,0,428,840),
       ('east',65,1,406,740),('lower',91,6,72,259),('west',90,11,385,666),
       ('line',121,15,188,504),('rise',83,15,504,546)]
assert sum(s[1] for s in shots)==720
def mix(a,b,u):return (1-u)*np.array(a)+u*np.array(b)
def seatrot(seat, v):
    angle = np.radians(90 * seat)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = np.asarray(v, dtype=float)
    return np.array([c * x - s * y, s * x + c * y, z])
def camera(f):
    a=0
    for name,n,ev,first,last in shots:
        if f<a+n:break
        a+=n
    u=(f-a)/(n-1);e=u*u*(3-2*u)
    k,_,s,end=events[ev];t=min(s+int(round(first+(last-first)*u)),len(bodies)-1)
    target=tiles[t,targets[ev],:3].astype(float); wrist=bodies[t,k,links.index('right_hand_base_link'),:3].astype(float)
    def loc(v):return seatrot(k,v)
    if name=='orbit':
        az=np.radians(-60+40*u);rad=2.79-.15*e
        eye=np.array([rad*np.cos(az),rad*np.sin(az),2.52+.14*u]);aim=np.array([0,0,.85]);lens=31+1.3*u
    elif name=='rub':
        eye=target+loc(mix([-.225,.195,.150],[-.171,.179,.122],e))
        aim=target+loc([.001,-.012,.022]);lens=48
    elif name=='turn':
        eye=loc(mix([.43,.80,1.53],[.31,.78,1.48],e))
        aim=.31*target+.69*loc([.04,-.55,1.30]);lens=30+.8*e
    elif name=='east':
        eye=target+loc(mix([-.27,.245,.143],[-.265,.20,.110],e));aim=.80*target+.20*wrist+loc([0,-.006,.012]);lens=36
    elif name=='lower':
        eye=target+loc(mix([-.19,.145,.128],[-.184,.177,.144],e));aim=target+loc([.002,-.009,.021]);lens=47
    elif name=='west':
        eye=loc(mix([.34,.27,1.69],[.28,.31,1.66],e));aim=.70*target+.30*wrist+loc([0,-.045,.030]);lens=38
    elif name=='line':
        row=tiles[-1,[targets[j] for j in [3,7,11,15]],:3].mean(axis=0)
        eye=row+loc(mix([-.166,-.206,.188],[-.128,-.186,.116],e))
        aim=mix(target,row,.12+.62*e)+loc([0,.003,.020]);lens=43-3*e
    else:
        az=np.radians(-142+22*u);rad=1.75-.37*e
        eye=np.array([rad*np.cos(az),rad*np.sin(az),3.00+.82*e]);aim=np.array([0,0,.81]);lens=28.5-1.3*e
    return int(t),np.asarray(eye),np.asarray(aim),float(lens),name,int(ev)
if __name__=='__main__':
 (ROOT/'shots.json').write_text(json.dumps([dict(shot=name,frames=n,turn=ev+1,source_start=int(events[ev,2])+first,source_end=min(int(events[ev,2])+last,len(bodies)-1)) for name,n,ev,first,last in shots],indent=2))
