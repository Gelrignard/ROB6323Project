#!/usr/bin/env python3
"""Offline reduced surface sampling benchmark, using exact same-link BVH visibility."""
import argparse, hashlib, io, json, tempfile, time, zipfile, importlib.util, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from scipy.stats import qmc
from numba import njit

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def samples(t,n,seed):
    cr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(cr,axis=1)*.5
    ids=np.flatnonzero(area>1e-18);require(len(ids)>0,'empty surface')
    norm=cr[ids]/(2*area[ids,None]);cen=t[ids].mean(1)
    z=np.floor((cen-cen.min(0))/np.maximum(np.ptp(cen,axis=0),1e-12)*1023).astype(np.int64);morton=np.zeros(len(ids),np.int64)
    for k in range(10):
        for j in range(3):morton|=((z[:,j]>>k)&1)<<(3*k+j)
    ax=np.argmax(abs(norm),axis=1);cls=2*ax+(norm[np.arange(len(ids)),ax]>=0)
    ids=ids[np.lexsort((morton,cls))];cdf=np.cumsum(area[ids]);total=cdf[-1]
    u=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.log2(n)));require(len(u)==n,'power of two required')
    chosen=ids[np.minimum(np.searchsorted(cdf,u[:,0]*total,side='right'),len(ids)-1)]
    s=np.sqrt(u[:,1]);bc=np.stack([1-s,s*(1-u[:,2]),s*u[:,2]],1)
    x=np.einsum('ni,nij->nj',bc,t[chosen]);norm=cr[chosen]/(2*area[chosen,None]);weights=np.full(n,total/n)
    require(np.isclose(weights.sum(),area.sum(),rtol=1e-12) and np.allclose(np.linalg.norm(norm,axis=1),1),'sample geometry')
    return tuple(np.ascontiguousarray(q) for q in (x,norm,weights,chosen))

def kernel(h,ray):
    deficit=h.deficit;blocked=ray.blocked
    @njit
    def calc(t,lo,hi,nodes,order,x,nl,weights,source,b,p,R,c,v,w,u,o,B,dep,lower,pix,width,beta,rec,frame,shear):
        F=np.zeros(3);M=np.zeros(3);power=0.;active=0;hidden=0
        for j in range(len(weights)):
            n=R@nl[j];pt=R@x[j]+p;arm=pt-c;vel=v+np.cross(w,arm);amb=u*(max(pt[2]-o[2],.25)/10.)**shear
            q=pt@B;delta=deficit(q[0],q[1],q[2],b,dep,lower,pix,width,beta,rec) if beta>0 else 0.
            rel=amb-vel-delta*(amb-frame);inc=-np.dot(rel,n)
            if inc<=0.:continue
            active+=1;direction=-(R.T@rel)/np.linalg.norm(rel)
            if blocked(x[j]+direction*1e-7,direction,source[j],t,lo,hi,nodes,order):hidden+=1;continue
            f=-.5*1.225*weights[j]*inc*inc*n;F+=f;M+=np.cross(arm,f);power+=np.dot(f,vel)
        return F,M,power,active,hidden
    return calc

def run(k,trees,samp,names,state,width,setup,beta,rec,shear=.14):
    p,R,c,v,w,u,o=state;B,dep,lower,speed=setup;fade=np.clip(speed/.1,0,1);beta*=fade*fade*(3-2*fade)
    F=np.zeros_like(p);M=np.zeros_like(p);pw=0.;active=hidden=0
    for b,name in enumerate(names):
        F[b],M[b],power,aa,bb=k(*trees[name],*samp[name],b,p[b],np.ascontiguousarray(R[b]),c[b],v[b],w[b],u,o,B,dep,lower,.0025,width,beta,rec,v[0],shear);pw+=power;active+=aa;hidden+=bb
    require(np.isfinite(F).all() and np.isfinite(M).all() and np.isfinite(pw),'nonfinite loads')
    require(abs(pw-np.sum(F*v+M*w))<1e-8*max(1,abs(pw)),'power reconstruction')
    return F,M,dict(power_w=float(pw),active_samples=int(active),hidden_samples=int(hidden))

def selftest(h,ray,k,n,seed):
    p=np.zeros((1,3));R=np.eye(3)[None];width=np.array([.4]);u=np.array([20.,0,0]);o=p[0];names=['box']
    def ev(t,v=p,w=p,wind=u):
        local={'box':t};state=(p,R,p,v,w,wind,o);setup=h.setup(local,names,p,R,p,v,wind,o,10.,0.,.25,.0025)
        return run(k,{'box':ray.tree(t)},{'box':samples(t,n,seed)},names,state,width,setup,0.,3.,0.)
    plate=np.array([[[0,0,0],[0,0,.25],[0,.4,0]],[[0,.4,.25],[0,.4,0],[0,0,.25]]],float)
    F,M,_=ev(plate);Fh,Mh,_=ev(np.concatenate([plate,plate+[.1,0,0]]));F0,M0,_=ev(plate,v=u[None]);
    xyz=np.array([[x,y,z] for x in (-.01,.01) for y in (-.2,.2) for z in (-.125,.125)]);hull=ConvexHull(xyz);tri=xyz[hull.simplices].copy();flip=np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3],1)<0;tri[flip]=tri[flip][:,[0,2,1]]
    w=np.array([[0.,0.,10.]]);Fs,Ms,d=ev(tri,w=w,wind=np.zeros(3));Fa,_,_=ev(tri,w=w,wind=np.array([-1e-6,0,0]));Fb,_,_=ev(tri,w=w,wind=np.array([1e-6,0,0]));expected=-.0122500765625
    r=dict(plate_force_relative=float(np.linalg.norm(F-[24.5,0,0])/24.5),plate_moment_relative=float(np.linalg.norm(M-[0,3.0625,-4.9])/np.linalg.norm([0,3.0625,-4.9])),hidden_plate_force_relative=float(np.linalg.norm(Fh-[24.5,0,0])/24.5),hidden_plate_moment_relative=float(np.linalg.norm(Mh-[0,3.0625,-4.9])/np.linalg.norm([0,3.0625,-4.9])),matched_flow_force_n=float(np.linalg.norm(F0)),matched_flow_moment_nm=float(np.linalg.norm(M0)),spin_force_n=float(np.linalg.norm(Fs)),spin_torque_relative=float(np.linalg.norm(Ms-[0,0,expected])/abs(expected)),spin_power_w=d['power_w'],reversal_jump_n=float(np.linalg.norm(Fb-Fa)))
    r['pass']=bool(max(r[x] for x in ('plate_force_relative','plate_moment_relative','hidden_plate_force_relative','hidden_plate_moment_relative','spin_torque_relative'))<=.05 and r['matched_flow_force_n']<1e-8 and r['matched_flow_moment_nm']<1e-8 and r['spin_force_n']<1e-8 and r['reversal_jump_n']<1e-5 and r['spin_power_w']<=0)
    return r

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','helper','dynamic-script','ray-script','reference28','reference112','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--max-cases',type=int,default=8);ap.add_argument('--seed',type=int,default=2026);a=ap.parse_args();require(1<=a.max_cases<=8 and not a.output.exists(),'invalid max-cases or output exists')
    r28=json.loads(a.reference28.read_text());r112=json.loads(a.reference112.read_text());require(r28['fine_rule']==28 and len(r28['rows'])==8 and r112['fine_rule']==112 and len(r112['rows'])==3,'reference suite mismatch')
    require(r28['source_hashes']==r112['source_hashes'] and r28['expanded_sha256']==r112['expanded_sha256'] and sha(a.ray_script)==r28['ray_sha256']==r112['ray_sha256'] and sha(a.helper)==r28['source_hashes']['helper'] and sha(a.dynamic_script)==DYNAMIC_SHA,'source mismatch')
    h=load('reduced_helper',a.helper);ray=load('reduced_ray',a.ray_script);mod=load('reduced_dynamic',a.dynamic_script);k=kernel(h,ray)
    budgets=(1024,4096,16384);tests={str(n):selftest(h,ray,k,n,a.seed) for n in budgets};print('Analytical diagnostics:',json.dumps(tests),flush=True)
    with zipfile.ZipFile(a.archive) as z,tempfile.TemporaryDirectory() as tmp:
        require(z.testzip() is None,'archive integrity');data={key:z.read(f) for key,f in [('mesh','g1_mesh_audit_20261130_113428_339661.zip'),('wake','g1_wake_gpu_fixture.npz'),('capture','g1_aero_substeps_20261130_123850_726479.npz')]};require(all(hashlib.sha256(v).hexdigest()==r28['source_hashes'][key] for key,v in data.items()),'archive member mismatch');p=Path(tmp)/'mesh.zip';p.write_bytes(data['mesh']);_,_,local,_=h.load(p)
        with np.load(io.BytesIO(data['wake']),allow_pickle=False) as q:fixture=dict(q)
        with np.load(io.BytesIO(data['capture']),allow_pickle=False) as q:cap=dict(q)
    names=list(fixture['body_names']);require(len(names)==30 and names[0]=='pelvis' and set(names)==set(local),'body mapping');width=fixture['width'];beta=float(fixture['beta']);rec=float(fixture['recovery']);trees={name:ray.tree(local[name]) for name in names}
    sample_sets={str(n):{name:samples(local[name],n,a.seed+b) for b,name in enumerate(names)} for n in budgets};print('BVHs and samples built',flush=True)
    def key(r):return tuple(r[x] for x in ('case','frame','env','condition'))
    fine={key(r):r for r in r112['rows']};require(set(fine)<=set(map(key,r28['rows'])),'unmatched reference states')
    rows=[];start=time.perf_counter()
    for r in r28['rows'][:a.max_cases]:
        i,t,e,condition=key(r);ref_rule='112' if key(r) in fine else '28';ref=(fine[key(r)] if ref_rule=='112' else r)['results'][ref_rule];pre=f'case{i}_';p,q,c,v,w,u=[cap[pre+x][t,e].astype(float) for x in ('body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w','reference_wind_world_mps')];o=cap[pre+'env_origins'][e].astype(float);anchor=p[0].copy();p-=anchor;c-=anchor;o-=anchor;R=Rotation.from_quat(q).as_matrix();u=u if condition=='captured' else np.zeros(3);state=(p,R,c,v,w,u,o)
        tick=time.perf_counter();setup=h.setup(local,names,p,R,c,v,u,o,10.,.14,.25,.0025);setup_s=time.perf_counter()-tick;out={}
        for n in budgets:
            tick=time.perf_counter();F,M,d=run(k,trees,sample_sets[str(n)],names,state,width,setup,beta,rec);elapsed=time.perf_counter()-tick;values=mod.report(F,M,c,p,o);err=mod.compare(values,ref);out[str(n)]=dict(results=values,diagnostics=d,comparison=err,pressure_visibility_s=elapsed,pass_5pct=all(x['relative']<=.05 for x in err.values()),calm_power_pass=condition!='calm' or d['power_w']<=1e-9)
        rows.append(dict(case=i,frame=t,env=e,condition=condition,reference_rule=int(ref_rule),wake_setup_s=setup_s,budgets=out));print(key(r),ref_rule,{n:round(100*max(x['relative'] for x in d['comparison'].values()),3) for n,d in out.items()},flush=True)
    summary={str(n):dict(cases_pass=sum(r['budgets'][str(n)]['pass_5pct'] for r in rows),calm_power_pass=all(r['budgets'][str(n)]['calm_power_pass'] for r in rows),analytical_pass=tests[str(n)]['pass'],mean_pressure_visibility_s=float(np.mean([r['budgets'][str(n)]['pressure_visibility_s'] for r in rows]))) for n in budgets}
    output=dict(note=__doc__,script_sha256=sha(__file__),reference28_sha256=sha(a.reference28),reference112_sha256=sha(a.reference112),source_hashes=r28['source_hashes'],ray_sha256=sha(a.ray_script),dynamic_sha256=sha(a.dynamic_script),seed=a.seed,analytical=tests,rows=rows,summary=summary,elapsed_s=time.perf_counter()-start,full_development_suite_completed=len(rows)==8)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2,allow_nan=False));print('Saved',a.output,summary,flush=True)
DYNAMIC_SHA='e8c41193c961e7a524aa0de36eab593565a4b9ac90d572da6f8b772962bc0b1e'
if __name__=='__main__':main()
