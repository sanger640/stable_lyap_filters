import mujoco, numpy as np, os, sys, json
from PIL import Image, ImageDraw
D='external/gso'; out={}; ims=[]
for m in sorted(os.listdir(D)):
    xml=f"""<mujoco><compiler meshdir="{os.path.abspath(D)}/{m}" texturedir="{os.path.abspath(D)}/{m}"/>
<asset><texture type="2d" name="t" file="texture.png"/><material name="m" texture="t"/><mesh name="v" file="model.obj"/>
{''.join(f'<mesh name="c{i}" file="model_collision_{i}.obj"/>' for i in range(64) if os.path.exists(f'{D}/{m}/model_collision_{i}.obj'))}</asset>
<visual><headlight diffuse="0.7 0.7 0.7"/></visual>
<worldbody><geom type="plane" size="1 1 0.1" rgba="0.9 0.9 0.9 1"/><body pos="0 0 0.3"><freejoint/><geom type="mesh" mesh="v" material="m" contype="0" conaffinity="0" mass="0"/>
{''.join(f'<geom type="mesh" mesh="c{i}" rgba="1 0 0 0" density="300"/>' for i in range(64) if os.path.exists(f'{D}/{m}/model_collision_{i}.obj'))}</body></worldbody></mujoco>"""
    mm=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(mm); mujoco.mj_forward(mm,d)
    vid=[i for i in range(mm.nmesh) if mm.mesh(i).name=='v'][0]; a,n=mm.mesh_vertadr[vid],mm.mesh_vertnum[vid]; v=mm.mesh_vert[a:a+n]
    lo,hi=v.min(0),v.max(0); ext=hi-lo; ncol=mm.ngeom-2
    # settle and see resting orientation
    for _ in range(2000): mujoco.mj_step(mm,d)
    R=d.xmat[1].reshape(3,3); tilt=float(np.degrees(np.arccos(abs(R[2,2]))))
    out[m]={"extent_cm":[round(100*x,1) for x in ext],"collision_pieces":int(ncol),"mass_g_at_300":round(1000*float(mm.body_mass[1]),0),"rest_tilt_deg":round(tilt,1)}
    print(m[:45].ljust(46), out[m], flush=True)
    r=mujoco.Renderer(mm,240,240); cam=mujoco.MjvCamera(); cam.lookat[:]=d.xpos[1]; cam.distance=0.45; cam.elevation=-15; cam.azimuth=120
    r.update_scene(d,cam); ims.append((m,Image.fromarray(r.render()))); r.close()
cols=8; rows=(len(ims)+cols-1)//cols; sheet=Image.new('RGB',(240*cols,(240+30)*rows),(255,255,255)); dr=ImageDraw.Draw(sheet)
for i,(m,im) in enumerate(ims):
    x,y=(i%cols)*240,(i//cols)*270; sheet.paste(im,(x,y+30)); e=out[m]['extent_cm']; dr.text((x+4,y+2),m[:34],fill=(0,0,0)); dr.text((x+4,y+15),f"{e[0]}x{e[1]}x{e[2]} cm, {out[m]['collision_pieces']} pieces",fill=(0,0,0))
sheet.save(sys.argv[1]); json.dump(out,open(sys.argv[2],'w'),indent=1)
