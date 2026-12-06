#!/usr/bin/env python3
"""Certified antithetic surface sampling and G1 holdout audit. Offline only."""
import argparse, json, hashlib, io, sys, tempfile, time, zipfile, importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def paired(base,t,n,seed):
    # Only pair a small, closed, outward-oriented convex shell with certified
    # centrally reflected vertices. Do not enforce symmetry on arbitrary links.
    v,ix=np.unique(t.reshape(-1,3),axis=0,return_inverse=True)
    center=v.mean(0);tol=1e-10*max(np.ptp(v,axis=0).max(),1e-12)
    residual=float(cKDTree(v).query(2*center-v)[0].max())
    meta=dict(paired=False,vertex_reflection_residual_m=residual,triangles=len(t))
    def fallback(reason):
        meta['reason']=reason;return base(t,n,seed),meta
    if residual>tol:return fallback('vertex reflection not certified')
    if len(t)>2048:return fallback('certificate size limit')
    ids=ix.reshape(-1,3);edges=np.sort(np.concatenate([ids[:,[0,1]],ids[:,[1,2]],ids[:,[2,0]]]),axis=1)
    if not np.all(np.unique(edges,axis=0,return_counts=True)[1]==2):return fallback('not a closed manifold')
    try:hull=ConvexHull(v)
    except Exception:return fallback('not a full-dimensional convex shell')
    cr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);mag=np.linalg.norm(cr,axis=1)
    if np.any(mag<=1e-18):return fallback('degenerate triangle')
    normal=cr/mag[:,None];eq=hull.equations
    d=np.einsum('tvc,fc->tvf',t-center,eq[:,:3])+(eq[:,:3]@center+eq[:,3])[None,None,:]
    if not np.all(np.any((np.max(abs(d),axis=1)<=tol)&(normal@eq[:,:3].T>=1-1e-10),axis=1)):return fallback('not an exterior convex triangulation')
    if not np.isclose(mag.sum()/2,hull.area,rtol=1e-10,atol=1e-15):return fallback('hull area mismatch')
    x,nl,w,src=base(t,n//2,seed);xp=2*center-x;npair=-nl;opposite=np.full(len(x),-1,np.int64)
    for j,tri in enumerate(t):
        ids=np.flatnonzero((opposite<0)&(npair@normal[j]>=1-1e-10)&(abs((xp-tri[0])@normal[j])<=tol))
        if not len(ids):continue
        e,f=tri[1]-tri[0],tri[2]-tri[0];a=xp[ids]-tri[0];ee,ef,ff=e@e,e@f,f@f;den=ee*ff-ef*ef
        u=(ff*(a@e)-ef*(a@f))/den;vv=(ee*(a@f)-ef*(a@e))/den
        opposite[ids[(u>=-1e-9)&(vv>=-1e-9)&(u+vv<=1+1e-9)]]=j
    if np.any(opposite<0):return fallback('reflected source triangle not located')
    out=tuple(np.ascontiguousarray(a) for a in (np.concatenate([x,xp]),np.concatenate([nl,npair]),np.tile(w*.5,2),np.concatenate([src,opposite])))
    require(len(out[0])==n and np.isclose(out[2].sum(),mag.sum()/2,rtol=1e-12),'paired area')
    require(np.max(abs(out[0][:n//2]+out[0][n//2:]-2*center))<=tol and np.array_equal(out[1][:n//2],-out[1][n//2:]),'pair geometry')
    meta.update(paired=True,reason='certified convex central symmetry',center_m=center.tolist());return out,meta

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','helper','dynamic-script','ray-script','reduced-script','quadrature-script','expanded','reference28','reference112','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--max-poses',type=int,default=4);a=ap.parse_args();require(0<=a.max_poses<=4 and not a.output.exists(),'invalid max-poses or output exists')
    r28=json.loads(a.reference28.read_text());r112=json.loads(a.reference112.read_text());expanded=json.loads(a.expanded.read_text())
    require(len(r28['rows'])==8 and r28['fine_rule']==28 and len(r112['rows'])==3 and r112['fine_rule']==112 and len(expanded['rows'])==48,'reference counts')
    require(r28['source_hashes']==r112['source_hashes']==expanded['source_hashes'] and sha(a.expanded)==r28['expanded_sha256']==r112['expanded_sha256'],'dataset mismatch')
    require(sha(a.ray_script)==expanded['script_sha256']==r28['ray_sha256'] and sha(a.helper)==r28['source_hashes']['helper'] and sha(a.quadrature_script)==r28['script_sha256'],'source mismatch')
    reduced=load('paired_reduced',a.reduced_script);require(sha(a.dynamic_script)==reduced.DYNAMIC_SHA,'dynamic source mismatch')
    h=load('paired_helper',a.helper);ray=load('paired_ray',a.ray_script);mod=load('paired_dynamic',a.dynamic_script);quad=load('paired_quad',a.quadrature_script);base=reduced.samples;k=reduced.kernel(h,ray)
    reduced.samples=lambda t,n,seed:paired(base,t,n,seed)[0]
    tests={str(n):reduced.selftest(h,ray,k,n,2026) for n in (1024,4096,16384)};print('Analytical:',json.dumps(tests),flush=True)
    xyz=np.array([[x,y,z] for x in (-.01,.01) for y in (-.2,.2) for z in (-.125,.125)]);hull=ConvexHull(xyz);t=xyz[hull.simplices].copy();flip=np.sum(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])*hull.equations[:,:3],1)<0;t[flip]=t[flip][:,[0,2,1]]
    Q=Rotation.from_rotvec([.3,.7,-.2]).as_matrix();_,cert=paired(base,t@Q.T+[.2,-.3,.1],1024,2026);require(cert['paired'],'rotated certificate')
    asym=t.copy();asym[np.all(asym==xyz[0],axis=-1)]+=np.array([.001,.002,.003]);old=base(asym,1024,2026);new,acert=paired(base,asym,1024,2026);require(not acert['paired'] and all(np.array_equal(x,y) for x,y in zip(old,new)),'asymmetric fallback altered')
    require(all(r['pass'] for r in tests.values()),'analytical gate failed')
    with zipfile.ZipFile(a.archive) as z,tempfile.TemporaryDirectory() as tmp:
        require(z.testzip() is None,'archive integrity');data={key:z.read(f) for key,f in [('mesh','g1_mesh_audit_20261130_113428_339661.zip'),('wake','g1_wake_gpu_fixture.npz'),('capture','g1_aero_substeps_20261130_123850_726479.npz')]};require(all(hashlib.sha256(v).hexdigest()==r28['source_hashes'][key] for key,v in data.items()),'archive member mismatch');p=Path(tmp)/'mesh.zip';p.write_bytes(data['mesh']);_,_,local,_=h.load(p)
        with np.load(io.BytesIO(data['wake']),allow_pickle=False) as q:fixture=dict(q)
        with np.load(io.BytesIO(data['capture']),allow_pickle=False) as q:cap=dict(q)
    names=list(fixture['body_names']);require(len(names)==30 and names[0]=='pelvis' and set(names)==set(local),'body mapping');width=fixture['width'];beta=float(fixture['beta']);rec=float(fixture['recovery'])
    sets={};certs={}
    for seed in (2026,2027):
        sets[str(seed)]={}
        for b,name in enumerate(names):
            sample,meta=paired(base,local[name],16384,seed+b);sets[str(seed)][name]=sample
            if seed==2026:certs[name]=meta
    print('Paired G1 links:',[name for name in names if certs[name]['paired']],flush=True)
    key=lambda r:tuple(r[x] for x in ('case','frame','env'))
    excluded={key(r) for r in r28['rows']};selected=[]
    for heading in range(4):
        pool=[r for r in expanded['rows'] if r['condition']=='captured' and r['case']==heading and key(r) not in excluded];require(pool,'empty heading holdout');selected.append(max(pool,key=lambda r:(r['selection_rotation_ratio'],-r['frame'],-r['env'])))
    require(len({key(r) for r in selected})==4,'holdout duplicate');print('Holdout poses:',[key(r) for r in selected],flush=True)
    trees={name:ray.tree(local[name]) for name in names};rk=ray.kernel(h);rule=ray.rule;ray.rule=lambda n:quad.composite(rule,n);quad.check_rule(rule)
    rows=[];start=time.perf_counter()
    for r in selected[:a.max_poses]:
        i,t,e=key(r);pre=f'case{i}_';p,q,c,v,w,u=[cap[pre+x][t,e].astype(float) for x in ('body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w','reference_wind_world_mps')];o=cap[pre+'env_origins'][e].astype(float);anchor=p[0].copy();p-=anchor;c-=anchor;o-=anchor;R=Rotation.from_quat(q).as_matrix()
        for condition,wind in [('captured',u),('calm',np.zeros(3))]:
            state=(p,R,c,v,w,wind,o);tick=time.perf_counter();F,M,d=ray.run(h,rk,trees,names,local,state,width,.0025,beta,rec,28);reference_s=time.perf_counter()-tick;ref=mod.report(F,M,c,p,o)
            setup=h.setup(local,names,p,R,c,v,wind,o,10.,.14,.25,.0025);out={}
            for seed in (2026,2027):
                tick=time.perf_counter();F,M,d2=reduced.run(k,trees,sets[str(seed)],names,state,width,setup,beta,rec);elapsed=time.perf_counter()-tick;val=mod.report(F,M,c,p,o);err=mod.compare(val,ref);out[str(seed)]=dict(results=val,diagnostics=d2,comparison=err,elapsed_s=elapsed,pass_5pct=all(z['relative']<=.05 for z in err.values()),calm_power_pass=condition!='calm' or d2['power_w']<=1e-9)
            rows.append(dict(case=i,frame=t,env=e,condition=condition,reference28=ref,reference_diagnostics=d,reference_s=reference_s,seeds=out));print(key(r),condition,{s:round(100*max(x['relative'] for x in v['comparison'].values()),4) for s,v in out.items()},flush=True)
    summary={s:dict(passes=sum(r['seeds'][s]['pass_5pct'] for r in rows),calm_pass=bool(rows) and all(r['seeds'][s]['calm_power_pass'] for r in rows)) for s in ('2026','2027')}
    out=dict(note=__doc__,script_sha256=sha(__file__),reduced_sha256=sha(a.reduced_script),source_hashes=r28['source_hashes'],expanded_sha256=sha(a.expanded),analytical=tests,rotated_certificate=cert,asymmetric_certificate=acert,g1_certificates=certs,selected_poses=[key(r) for r in selected],rows=rows,summary=summary,elapsed_s=time.perf_counter()-start,full_holdout_completed=len(rows)==8)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False));print('Saved',a.output,summary,flush=True)
if __name__=='__main__':main()
