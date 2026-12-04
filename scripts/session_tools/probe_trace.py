import sys; sys.path.insert(0,'eval')
import icwm_probe as PR, numpy as np
P=PR.P; sim=PR.R.PnpSimRand(sys.argv[1]); sim.reset(PR.IS.SEED0)
for _ in range(10): sim.execute(P.hold_action(sim))
np.set_printoptions(linewidth=250)
for j in range(len(sim.bodies)):
    for w,step in PR.probe_plan(sim,j):
        p_before=sim.data.xpos[sim.bodies].copy(); cur=np.array(sim.target,float)
        if isinstance(w,str):
            if w=='push':
                b=sim.bodies[j]; p0=sim.data.xpos[b].copy(); t0=P.tilts(sim)[j]
                for _ in range(int((PR.CLEAR+0.05)/0.002)):
                    cur=cur+step*0.002; sim.execute(np.r_[cur,1.0].astype(np.float32))
                    if np.linalg.norm(sim.data.xpos[b]-p0)>PR.MOVE_STOP or abs(P.tilts(sim)[j]-t0)>PR.TILT_STOP: break
            elif w=='back':
                for _ in range(8): cur=cur-step*0.004; sim.execute(np.r_[cur,1.0].astype(np.float32))
            else:
                for _ in range(9): cur=cur+[0,0,0.012]; sim.execute(np.r_[cur,1.0].astype(np.float32))
        else:
            for _ in range(80):
                cur=np.array(sim.target,float); dd=w-cur; nd=float(np.linalg.norm(dd))
                if nd<1e-4: break
                sim.execute(np.r_[cur+dd*min(1.0,step/nd),1.0].astype(np.float32))
        dp=np.linalg.norm(sim.data.xpos[sim.bodies]-p_before,axis=1)*1000
        if dp.max()>3: print('obj',j,'leg',w if isinstance(w,str) else np.round(w,3),'hand',np.round(sim.data.site_xpos[sim.site],3),'disp mm',np.round(dp,1))
