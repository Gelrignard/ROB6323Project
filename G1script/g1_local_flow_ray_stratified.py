#!/usr/bin/env python3
"""Stratified local-flow ray reference audit. Not CFD or training. Same force kernel as Step 60.6."""
import argparse, hashlib, io, json, tempfile, time, zipfile, importlib.util, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from numba import njit

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def tree(t):
    t=np.ascontiguousarray(t,dtype=float);lo=t.min(1);hi=t.max(1);cen=(lo+hi)/2;nodes=[];order=[]
    def build(ids):
        i=len(nodes);nodes.append(None);a=lo[ids].min(0);b=hi[ids].max(0)
        if len(ids)<=8:
            j=len(order);order.extend(ids.tolist());nodes[i]=(a,b,-1,-1,j,len(ids))
        else:
            axis=np.argmax(np.ptp(cen[ids],axis=0));idx=ids[np.argsort(cen[ids,axis],kind='stable')];mid=len(idx)//2;l=build(idx[:mid]);r=build(idx[mid:]);nodes[i]=(a,b,l,r,0,0)
        return i
    build(np.arange(len(t)));return t,np.array([n[0] for n in nodes]),np.array([n[1] for n in nodes]),np.array([n[2:] for n in nodes]),np.array(order)
@njit
def hit_box(x,d,lo,hi):
    a=0.;b=1e100
    for k in range(3):
        if abs(d[k])<1e-14:
            if x[k]<lo[k] or x[k]>hi[k]:return False
        else:
            q=(lo[k]-x[k])/d[k];r=(hi[k]-x[k])/d[k];a=max(a,min(q,r));b=min(b,max(q,r))
            if b<a:return False
    return True
@njit
def blocked(x,d,source,t,lo,hi,nodes,order):
    stack=np.empty(64,np.int64);stack[0]=0;top=1
    while top:
        top-=1;i=stack[top]
        if not hit_box(x,d,lo[i],hi[i]):continue
        l,r,j,count=nodes[i]
        if l>=0:
            stack[top]=l;stack[top+1]=r;top+=2;continue
        for k in range(j,j+count):
            f=order[k]
            if f==source:continue
            e1=t[f,1]-t[f,0];e2=t[f,2]-t[f,0];p=np.cross(d,e2);det=np.dot(e1,p)
            if abs(det)<1e-16:continue
            s=x-t[f,0];u=np.dot(s,p)/det
            if u< -1e-10 or u>1.+1e-10:continue
            q=np.cross(s,e1);v=np.dot(d,q)/det
            if v< -1e-10 or u+v>1.+1e-10:continue
            if np.dot(e2,q)/det>1e-7:return True
    return False

def rule(n):
    if n==3:return np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]]),np.ones(3)/3
    a,b=.059715871789770,.470142064105115;c,d=.797426985353087,.101286507323456
    return np.array([[1/3]*3,[a,b,b],[b,a,b],[b,b,a],[c,d,d],[d,c,d],[d,d,c]]),np.array([.225]+[.132394152788506]*3+[.125939180544827]*3)

def kernel(h):
    deficit=h.deficit
    @njit
    def calc(t,lo,hi,nodes,order,bc,weights,b,p,R,c,v,w,u,o,B,dep,lower,pix,width,beta,rec,frame,shear):
        F=np.zeros(3);M=np.zeros(3);power=0.;active=0;hidden=0
        for i in range(len(t)):
            cr=np.cross(t[i,1]-t[i,0],t[i,2]-t[i,0]);mag=np.linalg.norm(cr)
            if mag<1e-18:continue
            nl=cr/mag;n=R@nl
            for j in range(len(weights)):
                x=bc[j]@t[i];pt=R@x+p;arm=pt-c;vel=v+np.cross(w,arm);amb=u*(max(pt[2]-o[2],.25)/10.)**shear
                q=pt@B;delta=deficit(q[0],q[1],q[2],b,dep,lower,pix,width,beta,rec) if beta>0 else 0.
                rel=amb-vel-delta*(amb-frame);inc=-np.dot(rel,n)
                if inc<=0.:continue
                active+=1;direction=-(R.T@rel)/np.linalg.norm(rel)
                if blocked(x+direction*1e-7,direction,i,t,lo,hi,nodes,order):hidden+=1;continue
                f=-.5*1.225*(mag*.5*weights[j])*inc*inc*n;F+=f;M+=np.cross(arm,f);power+=np.dot(f,vel)
        return F,M,power,active,hidden
    return calc

def run(h,k,trees,names,local,state,width,pix,beta,rec,n=3,shear=.14):
    p,R,c,v,w,u,o=state;B,dep,lower,speed=h.setup(local,names,p,R,c,v,u,o,10.,shear,.25,pix);fade=np.clip(speed/.1,0,1);beta*=fade*fade*(3-2*fade);bc,weights=rule(n);F=np.zeros_like(p);M=np.zeros_like(p);pw=0.;active=hidden=0
    for b,name in enumerate(names):
        F[b],M[b],power,aa,bb=k(*trees[name],bc,weights,b,p[b],np.ascontiguousarray(R[b]),c[b],v[b],w[b],u,o,B,dep,lower,pix,width,beta,rec,v[0],shear);pw+=power;active+=aa;hidden+=bb
    require(np.isfinite(F).all() and np.isfinite(M).all(),'nonfinite loads');return F,M,dict(power_w=float(pw),active_samples=int(active),hidden_samples=int(hidden))

def split(t):
    a,b,c=t[:,0],t[:,1],t[:,2];ab=(a+b)/2;bc=(b+c)/2;ca=(c+a)/2
    return np.concatenate([np.stack([a,ab,ca],1),np.stack([ab,b,bc],1),np.stack([ca,bc,c],1),np.stack([ab,bc,ca],1)])

def tests(h,k):
    xyz=np.array([[x,y,z] for x in (-.01,.01) for y in (-.2,.2) for z in (-.125,.125)]);hull=ConvexHull(xyz);tri=xyz[hull.simplices].copy();flip=np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3],1)<0;tri[flip]=tri[flip][:,[0,2,1]]
    for _ in range(3):tri=split(tri)
    p=np.zeros((1,3));R=np.eye(3)[None];w=np.array([[0.,0.,10.]]);width=np.array([.4]);local={'box':tri};trees={'box':tree(tri)};rows=[];expected=-1.225*100*.25*(.01**4+.2**4)/4
    for ux in [-.01,-1e-6,0.,1e-6,.01]:
        F,M,d=run(h,k,trees,['box'],local,(p,R,p,p,w,np.array([ux,0,0]),p[0]),width,.0025,0.,3.,7,0.);rows.append(dict(wind_x_mps=ux,force_n=F[0].tolist(),moment_nm=M[0].tolist(),**d))
    f=np.linalg.norm(rows[2]['force_n']);err=abs(rows[2]['moment_nm'][2]-expected)/abs(expected);jump=np.linalg.norm(np.array(rows[3]['force_n'])-rows[1]['force_n']);require(f<1e-8 and err<.05 and jump<1e-5 and rows[2]['power_w']<=0,'spin symmetry/torque/reversal/passivity')
    Q=Rotation.from_rotvec([.3,.7,-.2]).as_matrix();F,M,_=run(h,k,trees,['box'],local,(p,Q[None],p,p,w@Q.T,p[0],p[0]),width,.0025,0.,3.,7,0.);require(np.linalg.norm(F)<1e-8 and np.linalg.norm(M[0]-Q@rows[2]['moment_nm'])<1e-8,'frame equivariance')
    plate=np.array([[[0,0,0],[0,0,.25],[0,.4,0]],[[0,.4,.25],[0,.4,0],[0,0,.25]]],float);wind=np.array([20.,0,0])
    for t in (plate,np.concatenate([plate,plate+[.1,0,0]])):
        F,M,_=run(h,k,{'box':tree(t)},['box'],{'box':t},(p,R,p,p,p,wind,p[0]),width,.0025,0.,3.,7,0.);require(np.allclose(F,[[24.5,0,0]]) and np.allclose(M,[[0,3.0625,-4.9]]),'plate or hidden plate')
    return dict(spin=rows,analytic_moment_z_nm=expected,spin_force_error_n=float(f),spin_torque_relative_error=float(err),reversal_jump_n=float(jump),plate_hidden_pass=True,frame_equivariance_pass=True)

def select_cases(old, limit):
    # One higher-rotation state per direction/window/environment; exclude the four smoke states.
    groups={}
    for row in old['rows']:
        i,t,e=(row[k] for k in ('case','frame','env'))
        if t==0 and e==0:continue
        groups.setdefault((row['window'],e,i),[]).append(row)
    require(len(groups)==24,'expected 4 directions x 3 windows x 2 environments')
    picked=[max(groups[g],key=lambda r:(r['diagnostics']['2.5']['max_rotation_to_translation_ratio'], -r['frame'])) for g in sorted(groups)]
    require(len({(r['case'],r['frame'],r['env']) for r in picked})==24,'duplicate case')
    return picked[:limit]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','helper','dynamic-script','previous','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--max-cases',type=int,default=24);a=ap.parse_args();require(not a.output.exists() and 0<=a.max_cases<=24,'output exists or max-cases invalid')
    old=json.loads(a.previous.read_text());require(len(old['rows'])==144 and old['full_refinement_pass'],'144-state validation required');require(sha(a.archive)==old['archive_sha256'] and sha(a.helper)==old['source_hashes']['helper'] and sha(a.dynamic_script)==old['dynamic_sha256'],'source hash mismatch');h=load('localray_helper',a.helper);mod=load('localray_reference',a.dynamic_script);k=kernel(h);test=tests(h,k);print('Analytical tests PASS',json.dumps(test),flush=True)
    rows=[];start=time.perf_counter()
    if a.max_cases:
        with zipfile.ZipFile(a.archive) as z,tempfile.TemporaryDirectory() as tmp:
            data={key:z.read(f) for key,f in [('mesh','g1_mesh_audit_20261130_113428_339661.zip'),('wake','g1_wake_gpu_fixture.npz'),('capture','g1_aero_substeps_20261130_123850_726479.npz')]};require(all(hashlib.sha256(v).hexdigest()==old['source_hashes'][key] for key,v in data.items()),'archive member hash');p=Path(tmp)/'mesh.zip';p.write_bytes(data['mesh']);_,_,local,_=h.load(p)
            with np.load(io.BytesIO(data['wake']),allow_pickle=False) as q:fixture=dict(q)
            with np.load(io.BytesIO(data['capture']),allow_pickle=False) as q:cap=dict(q)
        names=list(fixture['body_names']);require(len(names)==30 and names[0]=='pelvis' and set(names)==set(local),'body mapping');width=fixture['width'];beta=float(fixture['beta']);rec=float(fixture['recovery']);trees={name:tree(local[name]) for name in names};print('BVHs built',flush=True)
        selected=select_cases(old,a.max_cases);require(len(selected)==a.max_cases,'case selection')
        for r in selected:
            i,t,e=(r[j] for j in ('case','frame','env'));pre=f'case{i}_';p,q,c,v,w,u=[cap[pre+name][t,e].astype(float) for name in ['body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w','reference_wind_world_mps']];o=cap[pre+'env_origins'][e].astype(float);anchor=p[0].copy();p-=anchor;c-=anchor;o-=anchor;R=Rotation.from_quat(q).as_matrix()
            for label,wind in [('captured',u),('calm',np.zeros(3))]:
                state=(p,R,c,v,w,wind,o);values={};diagnostics={};timing={}
                for n in (3,7):
                    tick=time.perf_counter();F,M,d=run(h,k,trees,names,local,state,width,.0025,beta,rec,n);timing[str(n)]=time.perf_counter()-tick;values[str(n)]=mod.report(F,M,c,p,o);diagnostics[str(n)]=d
                comparison=mod.compare(values['3'],values['7']);against_old=mod.compare(values['7'],r['results']['2.5']) if label=='captured' else None
                rows.append(dict(case=i,frame=t,env=e,window=r['window'],physics_index=r['physics_index'],selection_rotation_ratio=r['diagnostics']['2.5']['max_rotation_to_translation_ratio'],condition=label,results=values,diagnostics=diagnostics,timing_s=timing,quadrature_comparison=comparison,against_old_raster=against_old));print(i,t,e,label,'max quad error',max(x['relative'] for x in comparison.values()),'power',diagnostics['7']['power_w'],flush=True)
    out=dict(note=__doc__,selection='highest rotation-to-translation ratio per direction/window/environment; excludes original four smoke states',requested_configurations=a.max_cases,completed_configurations=len(rows)//2,script_sha256=sha(__file__),previous_sha256=sha(a.previous),source_hashes=old['source_hashes'],analytical=test,rows=rows,elapsed_s=time.perf_counter()-start,quadrature_pass=bool(rows) and all(x['relative']<=.05 for r in rows for x in r['quadrature_comparison'].values()),calm_power_pass=bool(rows) and all(r['diagnostics'][n]['power_w']<=1e-9 for r in rows if r['condition']=='calm' for n in ('3','7')))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False));print('Saved',a.output,flush=True)
if __name__=='__main__':main()
