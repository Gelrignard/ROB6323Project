#!/usr/bin/env python3
"""Step 64.2: GPU mesh wake with frozen adaptive sampling.
Reuse validated FP32 pressure/visibility and GPU full triangle raster. No SAC edits.
No scoring of the previously viewed test split. Validation is a development gate.
"""
import argparse, hashlib, io, json, tempfile, time, zipfile, sys, importlib.util
from pathlib import Path
import numpy as np

LEVELS=np.array([1024,4096,8192,16384],dtype=int)
DEV_LIMIT=.04
GATE=.05

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def metrics(y,z,ids):
    F,M=y[...,:3],y[...,3:];f,m=z['F'][ids],z['M'][ids]
    ground=z['P'][ids,0].copy();ground[:,2]=z['O'][ids,2];arm=z['C'][ids]-ground[:,None]
    df,dm=F-f,M-m;dg=dm+np.cross(arm,df);mg=m+np.cross(arm,f)
    a=np.stack([np.linalg.norm(df.sum(1),axis=1),np.linalg.norm(dg.sum(1),axis=1),np.linalg.norm(df,axis=(1,2)),np.linalg.norm(dm,axis=(1,2))],1)
    den=np.stack([np.linalg.norm(f.sum(1),axis=1),np.linalg.norm(mg.sum(1),axis=1),np.linalg.norm(f,axis=(1,2)),np.linalg.norm(m,axis=(1,2))],1)
    e=a/np.maximum(den,1e-12);pw=np.sum(F*z['V'][ids]+M*z['W'][ids],axis=(1,2));calm=np.linalg.norm(z['U'][ids],axis=1)==0
    return dict(count=len(ids),pass_count=int(np.sum(e.max(1)<=GATE)),mean_relative=e.mean(0).tolist(),p95_relative=np.quantile(e,.95,axis=0).tolist(),max_relative=e.max(0).tolist(),max_absolute=a.max(0).tolist(),calm_count=int(calm.sum()),calm_pass_count=int(np.sum(pw[calm]<=1e-9)),calm_max_power_w=float(pw[calm].max()) if calm.any() else None),e,pw

def select_budget(Y,z,ids,budgets):
    # Y[level, row, link, (F,M)]. A triangle-inequality bound prevents
    # relying on cancellation between links for net force and ground moment.
    ref=np.concatenate([z['F'][ids],z['M'][ids]],-1);D=Y-ref[None];g=z['P'][ids,0].copy();g[:,2]=z['O'][ids,2];arm=z['C'][ids]-g[:,None];F,M=ref[...,:3],ref[...,3:];gm=M+np.cross(arm,F)
    den=np.maximum(np.stack([np.linalg.norm(F.sum(1),axis=1),np.linalg.norm(gm.sum(1),axis=1),np.linalg.norm(F,axis=(1,2)),np.linalg.norm(M,axis=(1,2))],1),1e-12)
    dF,dM=D[...,:3],D[...,3:];dG=dM+np.cross(arm[None],dF)
    a=np.stack([np.linalg.norm(dF,axis=-1)/den[None,:,None,0],np.linalg.norm(dG,axis=-1)/den[None,:,None,1],(np.linalg.norm(dF,axis=-1)/den[None,:,None,2])**2,(np.linalg.norm(dM,axis=-1)/den[None,:,None,3])**2],-1)
    power=np.sum(Y[...,:3]*z['V'][ids][None]+Y[...,3:]*z['W'][ids][None],axis=-1);calm=np.linalg.norm(z['U'][ids],axis=1)==0
    nb=Y.shape[2];choice=np.full(nb,len(LEVELS)-1,int);links=np.arange(nb)
    def bound(c):
        x=a[c,:,links,:].sum(0);x[:,2:]=np.sqrt(np.maximum(x[:,2:],0));return x
    def feasible(c):return bound(c).max()<=DEV_LIMIT and np.all(power[c,:,links].sum(0)[calm]<=1e-9)
    require(feasible(choice),'full-resolution reference fails conservative development gate')
    history=[]
    while True:
        best=None
        for b in links:
            for l in range(choice[b]):
                c=choice.copy();c[b]=l
                if feasible(c):
                    score=(int(budgets[choice[b],b]-budgets[l,b]),-float(bound(c).max()),-int(b),-int(l))
                    if best is None or score>best[0]:best=(score,c,b,l)
        if best is None:break
        _,choice,b,l=best;history.append(dict(link=int(b),level=int(l),samples=int(budgets[choice,links].sum()),bound_max=float(bound(choice).max())))
    result=Y[choice,:,links,:].transpose(1,0,2)
    _,e,_=metrics(result,z,ids);require(np.all(e<=bound(choice)+1e-12),'bound violated');return choice,history,bound(choice)

def selector_selftest():
    n=4;b=3;z={'F':np.ones((n,b,3)),'M':np.ones((n,b,3)), 'P':np.zeros((n,b,3)), 'O':np.zeros((n,3)), 'C':np.zeros((n,b,3)), 'V':-np.ones((n,b,3)), 'W':np.zeros((n,b,3)), 'U':np.zeros((n,3))};r=np.concatenate([z['F'],z['M']],-1);Y=np.repeat(r[None],4,0);Y[:3,:,0]*=2.;Y[0,:,1]*=1.2;budgets=np.tile(LEVELS[:,None],(1,b));c,_,bd=select_budget(Y,z,np.arange(n),budgets);require(np.array_equal(c,[3,1,0]),'selector selftest');return c.tolist()

def make_raster(wp):
    @wp.kernel
    def raster_gpu(tris:wp.array(dtype=wp.vec3), owners:wp.array(dtype=wp.int32), A:wp.array(dtype=wp.mat33), T:wp.array(dtype=wp.vec3), lower:wp.array2d(dtype=wp.float32), sizes:wp.array2d(dtype=wp.int32), depth:wp.array(dtype=wp.float32), ny:int,nz:int,h:float):
        e,k=wp.tid();b=owners[k];bi=e*30+b
        p0=A[bi]*tris[k*3]+T[bi];p1=A[bi]*tris[k*3+1]+T[bi];p2=A[bi]*tris[k*3+2]+T[bi];ly=lower[e,0];lz=lower[e,1]
        aa=p1[1]-p0[1];bb=p2[1]-p0[1];cc=p1[2]-p0[2];dd=p2[2]-p0[2];det=aa*dd-bb*cc
        if wp.abs(det)>1.0e-16:
            iy0=wp.max(0,int(wp.ceil((wp.min(p0[1],wp.min(p1[1],p2[1]))-ly)/h-0.5)));iy1=wp.min(sizes[e,0]-1,int(wp.floor((wp.max(p0[1],wp.max(p1[1],p2[1]))-ly)/h-0.5)))
            iz0=wp.max(0,int(wp.ceil((wp.min(p0[2],wp.min(p1[2],p2[2]))-lz)/h-0.5)));iz1=wp.min(sizes[e,1]-1,int(wp.floor((wp.max(p0[2],wp.max(p1[2],p2[2]))-lz)/h-0.5)))
            for i in range(iy0,iy1+1):
                y=ly+(float(i)+0.5)*h-p0[1]
                for j in range(iz0,iz1+1):
                    zz=lz+(float(j)+0.5)*h-p0[2];u=(dd*y-bb*zz)/det;v=(aa*zz-cc*y)/det
                    if u>=-1.0e-6 and v>=-1.0e-6 and u+v<=1.000001:
                        x=p0[0]+u*(p1[0]-p0[0])+v*(p2[0]-p0[0]);wp.atomic_max(depth,(bi*ny+i)*nz+j,x)
    return raster_gpu

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','helper','ray-script','reduced-script','paired-script','gpu-script','metadata','dataset','adaptive-json','adaptive-npz','output'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--batch',type=int,default=8);ap.add_argument('--iterations',type=int,default=5);ap.add_argument('--cpu-check-only',action='store_true');a=ap.parse_args();require(a.output.suffix=='.json' and not a.output.exists() and not a.output.with_suffix('.npz').exists() and 1<=a.batch<=16 and a.iterations>=1,'invalid settings/output');start=time.perf_counter();test=selector_selftest()
    meta=json.loads(a.metadata.read_text());require(meta['gpu_executed'] and sha(a.dataset)==meta['npz_sha256'],'dataset provenance');require(all(sha(getattr(a,k))==meta['input_script_hashes'][k] for k in ('helper','ray_script','reduced_script','paired_script','gpu_script')),'source hashes')
    with np.load(a.dataset,allow_pickle=False) as q:z=dict(q)
    require(list(z['body_names'])==meta['body_order'] and all(np.array_equal(z[k],[r[k] for r in meta['rows']]) for k in ('split','case','env','window','frame','kind')) and np.array_equal(z['U'],[r['wind'] for r in meta['rows']]),'row mapping')
    h=load('adaptive_helper',a.helper);ray=load('adaptive_ray',a.ray_script);red=load('adaptive_red',a.reduced_script);pair=load('adaptive_pair',a.paired_script);gpu=load('adaptive_gpu',a.gpu_script)
    with zipfile.ZipFile(a.archive) as arc,tempfile.TemporaryDirectory() as td:
        require(arc.testzip() is None,'archive CRC');raw=arc.read('g1_mesh_audit_20261130_113428_339661.zip');wraw=arc.read('g1_wake_gpu_fixture.npz');require(hashlib.sha256(raw).hexdigest()==meta['source_hashes']['mesh'] and hashlib.sha256(wraw).hexdigest()==meta['source_hashes']['wake'],'geometry hash');p=Path(td)/'mesh.zip';p.write_bytes(raw);_,_,local,_=h.load(p)
        with np.load(io.BytesIO(wraw),allow_pickle=False) as q:width=q['width'];beta=float(q['beta']);rec=float(q['recovery']);require(list(q['body_names'])==meta['body_order'],'body order')
    names=meta['body_order'];nb=len(names);require(nb==30 and names[0]=='pelvis' and set(names)==set(local),'geometry mapping');budgets=LEVELS[:,None]*np.array([4 if n=='torso_link' else 1 for n in names])[None];require(budgets[-1].sum()==meta['samples_per_robot']==540672,'full count');tr=np.flatnonzero(z['split']=='train');va=np.flatnonzero(z['split']=='validation');require(len(tr)==768 and len(va)==256,'split counts');require(not set(tr)&set(va),'split overlap')
    trees={n:ray.tree(local[n]) for n in names};sets=[]
    for k in range(len(LEVELS)):
        sets.append({n:pair.paired(red.samples,local[n],int(budgets[k,b]),2026+b)[0] for b,n in enumerate(names)})
    print('Geometry and four sampling tiers built',flush=True)
    base=red.samples;red.samples=lambda t,n,seed:pair.paired(base,t,n,seed)[0]
    kr=red.kernel(h,ray);tests={str(n):red.selftest(h,ray,kr,int(n),2026) for n in sorted(set(budgets.ravel()))};red.samples=base;require(all(v['pass'] for v in tests.values()),'analytical gate')
    def state(i):return tuple(z[k][i] for k in 'P R C V W U O'.split())
    def setup(s):return h.setup(local,names,*[s[j] for j in (0,1,2,3,5,6)],10.,.14,.25,.0025)
    ids=tr[:2];cpu=[]
    for i in ids:
        s=state(i);F,M,_=red.run(kr,trees,sets[-1],names,s,width,setup(s),beta,rec);cpu.append(np.concatenate([F,M],-1))
    cpu=np.asarray(cpu);stats,_,_=metrics(cpu,z,ids);require(max(stats['max_relative'])<=.01,'CPU full sample replay failed');print('CPU replay',stats,flush=True)
    out=dict(note=__doc__,script_sha256=sha(__file__),metadata_sha256=sha(a.metadata),dataset_sha256=sha(a.dataset),source_hashes=meta['source_hashes'],body_order=names,budgets=budgets.tolist(),selector_selftest=test,analytical=tests,cpu_replay=stats,cpu_replay_ids=ids.tolist(),gpu_executed=False,development_margin=DEV_LIMIT,acceptance_threshold=GATE)
    ad=json.loads(a.adaptive_json.read_text());require(ad['development_pass'] and ad['gpu_executed'] and sha(a.adaptive_npz)==ad['npz_sha256'] and sha(a.metadata)==ad['metadata_sha256'] and sha(a.dataset)==ad['dataset_sha256'],'adaptive provenance')
    with np.load(a.adaptive_npz,allow_pickle=False) as f:q=dict(f)
    require(np.array_equal(q['train_ids'],tr) and np.array_equal(q['validation_ids'],va),'prior row mapping')
    c,history,bound=select_budget(q['train_level_wrenches'],z,tr,budgets);require(np.array_equal(c,q['choice']) and history==ad['selection_history'] and np.array_equal(bound,q['train_bound']),'selection replay')
    check,e,pw=metrics(q['validation_adaptive'],z,va);require(check==ad['validation'] and np.array_equal(e,q['validation_relative']) and np.array_equal(pw,q['validation_power']),'prior validation replay')
    samp={n:sets[c[b]][n] for b,n in enumerate(names)};N=int(budgets[c,np.arange(nb)].sum());require(N==139264 and dict(zip(names,budgets[c,np.arange(nb)].tolist()))==ad['selected_budgets'],'frozen budget')
    import torch
    from scipy.spatial import ConvexHull
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    hv=[];hb=[]
    for b,n in enumerate(names):
        v=np.unique(local[n].reshape(-1,3),axis=0);v=v[ConvexHull(v).vertices];hv.append(v);hb.extend([b]*len(v))
    hv=np.concatenate(hv);hb=np.array(hb);tri=np.concatenate([local[n] for n in names]);owner=np.repeat(np.arange(nb),[len(local[n]) for n in names]).astype(np.int32);require(len(tri)==394788,'mesh count')
    def tensors(ix,dev):return tuple(torch.as_tensor(z[k][ix],device=dev,dtype=torch.float32).contiguous() for k in 'P R C V W U O'.split())
    ix=va[np.linspace(0,len(va)-1,8,dtype=int)];gs=h.gpu_frames(tensors(ix,'cpu'),h.grouped_hulls(hv,hb,'cpu'),.0025);checks=[]
    for j,i in enumerate(ix):
        B,d,lo,sp=h.cpu_reference(local,names,state(i),.0025);be=float(np.max(abs(B-gs[7][j].numpy())));le=float(np.max(abs(lo-gs[8][j].numpy())));sz=gs[9][j].numpy();require(be<=1e-5 and le<=1e-5 and max(abs(sz-np.array(d.shape[1:])))<=1,'frame preflight');checks.append(dict(id=int(i),basis_error=be,lower_error_m=le,cpu_grid=list(d.shape[1:]),fp32_grid=sz.tolist()))
    out.update(adaptive_json_sha256=sha(a.adaptive_json),adaptive_npz_sha256=sha(a.adaptive_npz),samples_total=N,selected_budgets=ad['selected_budgets'],triangles=len(tri),hull_vertices=len(hv),cpu_frame_checks=checks,training_approved=False)
    print('CPU frame preflight passed',flush=True)
    if not a.cpu_check_only:
        import warp as wp
        gpu.wp=wp;wp.init();dev=a.device;require(wp.get_device(dev).is_cuda,'CUDA required');kernel=gpu.make_gpu();raster=make_raster(wp)
        def arr(x,dt):return wp.array(np.ascontiguousarray(x),dtype=dt,device=dev)
        def geom(samp):
            geo=gpu.flatten(trees,samp,names);perm=np.lexsort((geo['source'],geo['owner']))
            for n in ('x','normal','weight','source','owner'):geo[n]=geo[n][perm]
            vals=[arr(geo[n].astype(np.float32) if geo[n].dtype.kind=='f' else geo[n],dt) for n,dt in [('tri',wp.vec3),('lo',wp.vec3),('hi',wp.vec3),('nodes',wp.int32),('order',wp.int32),('roots',wp.int32),('x',wp.vec3),('normal',wp.vec3),('weight',wp.float32),('source',wp.int32),('owner',wp.int32)]]
            return vals,len(geo['weight'])
        candidate=geom(samp);require(candidate[1]==N,'candidate size');wd=arr(width.astype(np.float32),wp.float32);rt=arr(tri.reshape(-1,3).astype(np.float32),wp.vec3);ow=arr(owner,wp.int32);groups=h.grouped_hulls(hv,hb,dev)
        def sync():torch.cuda.synchronize(dev);wp.synchronize_device(dev)
        def run(st,inspect=False):
            E=len(st[0]);sync();t0=time.perf_counter();P,R,C,V,W,U,O,B,lo,sizes,speed=h.gpu_frames(st,groups,.0025);ny,nz=map(int,sizes.amax(0).tolist());require(0<ny<=1024 and 0<nz<=1024,'grid overflow');A=(B.transpose(1,2)[:,None]@R).reshape(-1,3,3).contiguous();T=(P@B).reshape(-1,3).contiguous();f=(speed/.1).clamp(0,1);bet=(beta*f*f*(3-2*f)).contiguous();d=torch.full((E,nb,ny,nz),-torch.inf,device=dev,dtype=torch.float32);lo=lo.contiguous();sizes=sizes.contiguous();sync();t1=time.perf_counter()
            wp.launch(raster,dim=(E,len(tri)),inputs=[rt,ow,wp.from_torch(A,dtype=wp.mat33),wp.from_torch(T,dtype=wp.vec3),wp.from_torch(lo),wp.from_torch(sizes),wp.from_torch(d.reshape(-1)),ny,nz,.0025],device=dev);sync();t2=time.perf_counter()
            pp=P.reshape(-1,3).contiguous();rr=R.reshape(-1,3,3).contiguous();cc=C.reshape(-1,3).contiguous();vv=V.reshape(-1,3).contiguous();ww=W.reshape(-1,3).contiguous();uu=U.contiguous();oo=O.contiguous();bb=B.contiguous();args=[wp.from_torch(pp,dtype=wp.vec3),wp.from_torch(rr,dtype=wp.mat33)]+[wp.from_torch(x,dtype=wp.vec3) for x in (cc,vv,ww,uu,oo)]+[wp.from_torch(bb,dtype=wp.mat33),wp.from_torch(lo),wp.from_torch(d.reshape(-1)),wd,wp.from_torch(bet),wp.from_torch(sizes),ny,nz,nb,float(rec),.14]
            outw=wp.zeros((E*nb,6),dtype=wp.float32,device=dev);counts=wp.zeros((E*nb,2),dtype=wp.int32,device=dev);wp.launch(kernel,dim=(E,N),inputs=candidate[0]+args+[0,outw,counts],device=dev);sync();t3=time.perf_counter();v=outw.numpy().reshape(E,nb,6).astype(float);require(np.isfinite(v).all(),'nonfinite output');return v,np.array([t1-t0,t2-t1,t3-t2,t3-t0]),(d.cpu().numpy(),sizes.cpu().numpy(),B.cpu().numpy(),lo.cpu().numpy(),P.cpu().numpy(),R.cpu().numpy()) if inspect else None
        # Map diagnostics against CPU raster on the same FP32 frame and grid.
        _,_,maps=run(tensors(ix,dev),True);depth,szs,B,lo,P,R=maps;map_checks=[]
        for j,i in enumerate(ix):
            ny,nz=map(int,szs[j]);bad=0;union=0;err=0.
            for b,n in enumerate(names):
                world=((local[n].astype(np.float32)@R[j,b].T+P[j,b])@B[j]).astype(float);world[:,:,0]*=-1;ref,_=h.raster(world,lo[j].astype(float),.0025,ny,nz);ref=-ref;got=depth[j,b,:ny,:nz];m1=np.isfinite(ref);m2=np.isfinite(got);both=m1&m2;bad+=int((m1^m2).sum());union+=int((m1|m2).sum());err=max(err,float(np.max(abs(ref[both]-got[both]))) if both.any() else 0.)
            map_checks.append(dict(id=int(i),mask_mismatch=bad,union_pixels=union,mask_fraction=bad/max(union,1),max_common_depth_error_m=err))
        pred=[];tim=[]
        for j in range(0,len(va),a.batch):
            ids=va[j:j+a.batch];v,t,_=run(tensors(ids,dev));pred.extend(v);tim.append(t)
            if j%64==0:print('Validation',j+len(ids),'/',len(va),flush=True)
        pred=np.asarray(pred);stats,e,pw=metrics(pred,z,va);ref=dict(z);ref['F']=z['F'].copy();ref['M']=z['M'].copy();ref['F'][va]=q['validation_adaptive'][...,:3];ref['M'][va]=q['validation_adaptive'][...,3:];equiv,ee,_=metrics(pred,ref,va);bench=[]
        for E in (1,4,8,16):
            st=tensors(va[:E],dev);run(st);tt=[];torch.cuda.reset_peak_memory_stats(dev)
            for _ in range(a.iterations):_,t,_=run(st);tt.append(t)
            med=np.median(tt,axis=0);bench.append(dict(batch=E,frame_allocate_s=float(med[0]),raster_s=float(med[1]),pressure_s=float(med[2]),total_s=float(med[3]),torch_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(dev))))
        passed=max(equiv['max_relative'])<=.01 and stats['pass_count']==len(va) and stats['calm_pass_count']==stats['calm_count']
        npz=a.output.with_suffix('.npz');a.output.parent.mkdir(parents=True,exist_ok=True)
        with npz.open('xb') as f:np.savez_compressed(f,validation_ids=va,validation_gpu=pred,validation_relative=e,validation_equivalence_relative=ee,validation_power=pw,batch_times=np.asarray(tim))
        out.update(gpu_executed=True,warp_version=wp.__version__,validation=stats,equivalence=equiv,implementation_gate=.01,reference_gate=.05,map_checks=map_checks,benchmark=bench,validation_stage_s=np.sum(tim,axis=0).tolist(),npz_sha256=sha(npz),development_pass=bool(passed))
    out['elapsed_s']=time.perf_counter()-start;a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print('Saved',a.output,flush=True)
if __name__=='__main__':main()
