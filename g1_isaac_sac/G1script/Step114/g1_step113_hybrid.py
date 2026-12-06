"""Step113 pilot: frozen SAC with bounded DIAL command-space correction.
Prediction is full articulated MuJoCo, with an inferred equivalent torso push.
No simulator aerodynamic force or wind input is passed to the controller.
"""
import copy, math, time, json
from types import SimpleNamespace
import numpy as np
from g1_step113_dial import DialConfig, DIALOptimizer

LIMIT=np.array([.15,.30])
BOUNDS=np.array([.25,.8])
REPLAN=5
HORIZON=10

def command(base, correction):
    out=np.asarray(base,dtype=np.float32).copy()
    # Do not increase the magnitude of an already out-of-range nominal command.
    bound=np.maximum(BOUNDS,np.abs(out[1:]))
    out[1:]=np.clip(out[1:]+LIMIT*np.clip(correction,-1,1),-bound,bound)
    return out

def prediction_wrenches(mode, applied, torso, center, radius):
    """Three deterministic probes; applied is last sampled plant wrench (oracle only)."""
    applied=np.asarray(applied,dtype=float)
    out=np.zeros((3,*applied.shape),dtype=float)
    if mode=='oracle_distributed':
        out[:]=applied
    elif mode=='oracle_torso':
        out[:,torso,:2]=applied[:,:2].sum(axis=0)
    elif mode=='observer':
        out[:,torso,:2]=center
    else:
        raise ValueError(mode)
    out[:,torso,1]+=np.array([0.,radius,-radius])
    return out

def snapshot(d):
    return SimpleNamespace(time=float(d.time),qpos=d.qpos.copy(),qvel=d.qvel.copy())

class Hybrid:
    def __init__(self,mj,m,actor,torch, b,qids,vids,aids,defaults,active,terms,obs_frame,seed,mode="observer"):
        from g1_step113_observer import ForceObserver
        self.mj=mj;self.m=m;self.actor=actor;self.torch=torch;self.b=b
        self.qids=qids;self.vids=vids;self.aids=aids;self.defaults=defaults;self.active=active
        self.terms=terms;self.obs_frame=obs_frame
        self.mode=mode
        self.observer=ForceObserver(m,.02)
        self.opt=DIALOptimizer(2,DialConfig(samples=6,horizon_steps=HORIZON,knot_intervals=2,iterations=2,init_iterations=2,sigma=.6,freeze_first=False),seed=seed+113)
        self.plan=np.zeros((HORIZON+1,2));self.records=[];self.estimate=self.observer.estimate
        self.rng=np.random.default_rng(0) # noise disabled
        self.torso=m.body('torso_link').id
        self.jp=np.zeros((3,m.nv));self.jr=np.zeros((3,m.nv))
        self.data=[mj.MjData(m) for _ in range((self.opt.config.samples+1)*3)]
    def update(self,prev,target,d):
        if self.mode!="bypass":self.estimate=self.observer.update(prev,target,snapshot(d))
    def _rollouts(self,d,hist,fb,base,controls):
        mj,m=self.mj,self.m
        # Three probes: center and opposite lateral uncertainty offsets.
        center=self.estimate.center_N;rad=self.estimate.radius_N
        wrenches=prediction_wrenches(self.mode,d.xfrc_applied,self.torso,center,rad)
        n=len(controls);N=n*3
        assert N<=len(self.data)
        ds=self.data[:N]; hs=np.repeat(hist[None],N,axis=0)
        fbs=[copy.deepcopy(fb) for _ in range(N)]
        cmds=np.repeat(base[None],N,axis=0);valid=np.ones(N,dtype=bool);cost=np.zeros(N)
        for i,p in enumerate(ds):
            mj.mj_resetData(m,p);p.time=d.time;p.qpos[:]=d.qpos;p.qvel[:]=d.qvel
            p.ctrl[:]=d.ctrl;p.qacc_warmstart[:]=d.qacc_warmstart
            p.xfrc_applied[:]=wrenches[i%3];mj.mj_forward(m,p)
        for k in range(HORIZON):
            for i in range(N):hs[i,0,9:12]=command(cmds[i],controls[i//3,k])
            acts=self.actor(self.torch.from_numpy(hs.reshape(N,336).copy())).numpy()
            if acts.shape!=(N,14):raise RuntimeError("SAC batched actor interface mismatch")
            for i,p in enumerate(ds):
                if not valid[i]:continue
                a=acts[i]
                if not np.isfinite(a).all() or np.max(np.abs(a))>1.00001:
                    valid[i]=False;cost[i]+=1e5;continue
                target=self.defaults.copy();target[self.active]+=.5*a;p.ctrl[self.aids]=target
                t=float(p.time)
                for _ in range(10):mj.mj_step(m,p)
                mj.mj_forward(m,p)
                if not(np.isfinite(p.qpos).all() and np.isfinite(p.qvel).all() and np.isfinite(a).all() and abs(p.time-t-.02)<1e-7):
                    valid[i]=False;cost[i]+=1e5;continue
                R=p.xmat[self.b].reshape(3,3);pos=p.xpos[self.b];yaw=math.atan2(R[1,0],R[0,0]);mj.mj_jacBodyCom(m,p,self.jp,self.jr,self.b)
                vel=np.r_[self.jr@p.qvel,self.jp@p.qvel];tilt=math.acos(float(np.clip(R[2,2],-1,1)))
                ey=pos[1]-fb.y0
                cost[i]+= 4*(vel[3]-.5)**2 + 6*vel[4]**2 + 5*ey**2 + 2*yaw**2 + 3*tilt**2 + 30*max(0.,.60-pos[2])**2 + .08*np.sum(np.clip(controls[i//3,k],-1,1)**2)
                if pos[2]<.45 or R[2,2]<=.5:
                    valid[i]=False;cost[i]+=1e5;continue
                cmds[i]=fbs[i].update(*pos[:2],yaw)
                frame=self.obs_frame(R,vel,p.qpos[self.qids],p.qvel[self.vids],self.defaults,cmds[i],a,self.terms,self.rng,False)
                hs[i]=np.concatenate([frame[None],hs[i,:3]],axis=0)
        cost=cost.reshape(n,3)/HORIZON
        return .5*cost.mean(axis=1)+.5*cost.max(axis=1)
    def choose(self,k,d,hist,fb,base):
        if self.mode=="bypass":return np.asarray(base,dtype=np.float32).copy()
        start=time.perf_counter();row=None
        if k%REPLAN==0:
            old=self.plan.copy()
            # Always include the zero-correction baseline in an independent check.
            zero=np.zeros_like(old)
            def score(u):return self._rollouts(d,hist,fb,base,np.clip(u,-1,1))
            # Start with zero each time: deliberately avoid stale warm-start plans.
            result=self.opt.optimize(np.zeros((3,2)),score,selection='best_sample')
            final=np.clip(result.controls,-1,1)
            vals=score(np.stack([zero,final]))
            accept=bool(np.isfinite(vals[1]) and vals[1]+1e-8<vals[0])
            self.plan=final if accept else zero
            row=dict(step=k,time_s=float(d.time),baseline_cost=float(vals[0]),candidate_cost=float(vals[1]),accepted=accept,force=self.estimate.diagnostics(),optimizer=list(result.diagnostics),plan=self.plan.tolist(),planning_ms=1000*(time.perf_counter()-start))
            row["prediction_mode"]=self.mode
            row["prediction_center_wrench_sum"]=prediction_wrenches(self.mode,d.xfrc_applied,self.torso,self.estimate.center_N,self.estimate.radius_N)[0].sum(axis=0).tolist()
            self.records.append(row)
        return command(base,self.plan[k%REPLAN])
    def close(self):self.observer.close()
