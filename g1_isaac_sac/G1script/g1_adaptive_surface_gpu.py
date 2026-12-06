#!/usr/bin/env python3
"""Step 64.1: select fixed link-specific sample budgets from training rows only.
Reuse validated FP32 pressure/visibility and CPU exact mesh wake. No SAC edits.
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

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','helper','ray-script','reduced-script','paired-script','gpu-script','metadata','dataset','output'):ap.add_argument('--'+k,type=Path,required=True)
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
    if not a.cpu_check_only:
        import warp as wp
        gpu.wp=wp;wp.init();dev=a.device;require(wp.get_device(dev).is_cuda,'CUDA required');kernel=gpu.make_gpu()
        def arr(x,dt):return wp.array(np.ascontiguousarray(x),dtype=dt,device=dev)
        def geom(samp):
            geo=gpu.flatten(trees,samp,names);perm=np.lexsort((geo['source'],geo['owner']))
            for n in ('x','normal','weight','source','owner'):geo[n]=geo[n][perm]
            vals=[arr(geo[n].astype(np.float32) if geo[n].dtype.kind=='f' else geo[n],dt) for n,dt in [('tri',wp.vec3),('lo',wp.vec3),('hi',wp.vec3),('nodes',wp.int32),('order',wp.int32),('roots',wp.int32),('x',wp.vec3),('normal',wp.vec3),('weight',wp.float32),('source',wp.int32),('owner',wp.int32)]]
            return vals,len(geo['weight'])
        geos=[geom(s) for s in sets];wd=arr(width.astype(np.float32),wp.float32)
        def prepare(ix):
            tick=time.perf_counter();st=[state(i) for i in ix];su=[setup(s) for s in st];ts=time.perf_counter()-tick;E=len(st);ny=max(s[1].shape[1] for s in su);nz=max(s[1].shape[2] for s in su);require(ny<=1024 and nz<=1024,'wake grid too large');dep=np.full((E,nb,ny,nz),-np.inf,np.float32);sz=[];bb=[]
            for j,(B,d,l,speed) in enumerate(su):
                y,zs=d.shape[1:];dep[j,:,:y,:zs]=d;sz.append((y,zs));f=np.clip(speed/.1,0,1);bb.append(beta*f*f*(3-2*f))
            P,R,C,V,W,U,O=[np.stack([s[j] for s in st]).astype(np.float32) for j in range(7)];args=[arr(P.reshape(-1,3),wp.vec3),arr(R.reshape(-1,3,3),wp.mat33),arr(C.reshape(-1,3),wp.vec3),arr(V.reshape(-1,3),wp.vec3),arr(W.reshape(-1,3),wp.vec3),arr(U,wp.vec3),arr(O,wp.vec3),arr(np.stack([s[0] for s in su]).astype(np.float32),wp.mat33),arr(np.stack([s[2] for s in su]).astype(np.float32),wp.float32),arr(dep.reshape(-1),wp.float32),wd,arr(np.array(bb,np.float32),wp.float32),arr(np.array(sz,np.int32),wp.int32),ny,nz,nb,float(rec),.14];wp.synchronize_device(dev);return args,ts
        def evaluate(g,args,E,iters=1):
            geo,N=g;o=wp.zeros((E*nb,6),dtype=wp.float32,device=dev);counts=wp.zeros((E*nb,2),dtype=wp.int32,device=dev)
            def run():o.zero_();counts.zero_();wp.launch(kernel,dim=(E,N),inputs=geo+args+[0,o,counts],device=dev);wp.synchronize_device(dev)
            run();tt=[]
            for _ in range(iters):t=time.perf_counter();run();tt.append(time.perf_counter()-t)
            v=o.numpy().reshape(E,nb,6).astype(float);require(np.isfinite(v).all(),'nonfinite GPU output');return v,float(np.median(tt))
        Y=np.empty((4,len(tr),nb,6));wake_s=0.;kernel_s=np.zeros(4)
        for j in range(0,len(tr),a.batch):
            ix=tr[j:j+a.batch];args,ts=prepare(ix);wake_s+=ts
            for k,g in enumerate(geos):Y[k,j:j+len(ix)],dt=evaluate(g,args,len(ix));kernel_s[k]+=dt
            if j%64==0:print('Calibration',j+len(ix),'/',len(tr),flush=True)
        replay,_,_=metrics(Y[-1],z,tr);require(max(replay['max_relative'])<=.01,'GPU full replay');choice,history,bound=select_budget(Y,z,tr,budgets);samp={n:sets[choice[b]][n] for b,n in enumerate(names)};candidate=geom(samp);expected=Y[choice,:,np.arange(nb),:].transpose(1,0,2);train_stats,_,_=metrics(expected,z,tr);print('Frozen budgets',dict(zip(names,budgets[choice,np.arange(nb)].tolist())),flush=True)
        # Replay actual mixed kernel against the independently assembled load array.
        ix=tr[:a.batch];args,_=prepare(ix);mixed,_=evaluate(candidate,args,len(ix));relative=np.linalg.norm((mixed-expected[:len(ix)]).reshape(len(ix),-1),axis=1)/np.maximum(np.linalg.norm(expected[:len(ix)].reshape(len(ix),-1),axis=1),1e-12);require(relative.max()<=.01,'mixed geometry mismatch')
        pred=[];full=[];va_wake=0.;va_times=[0.,0.]
        for j in range(0,len(va),a.batch):
            ix=va[j:j+a.batch];args,ts=prepare(ix);va_wake+=ts
            for k,(g,store) in enumerate(((geos[-1],full),(candidate,pred))):v,dt=evaluate(g,args,len(ix));store.extend(v);va_times[k]+=dt
        pred=np.asarray(pred);full=np.asarray(full);val,e,pw=metrics(pred,z,va);fullval,_,_=metrics(full,z,va);require(max(fullval['max_relative'])<=.01,'validation full replay');bench=[]
        for E in (1,4,8,16):
            ix=tr[:E];args,ts=prepare(ix);row={'batch':E,'cpu_wake_s':ts}
            for label,g in [('full',geos[-1]),('adaptive',candidate)]:_,dt=evaluate(g,args,E,a.iterations);row[label+'_median_s']=dt
            bench.append(row)
        npz=a.output.with_suffix('.npz');a.output.parent.mkdir(parents=True,exist_ok=True)
        with npz.open('xb') as f:np.savez_compressed(f,train_ids=tr,train_level_wrenches=Y,choice=choice,train_bound=bound,validation_ids=va,validation_adaptive=pred,validation_full=full,validation_relative=e,validation_power=pw)
        out.update(gpu_executed=True,warp_version=wp.__version__,train_full_replay=replay,train_selected=train_stats,train_bound_max=bound.max(0).tolist(),selection_history=history,selected_budgets=dict(zip(names,budgets[choice,np.arange(nb)].tolist())),samples_total=candidate[1],validation=val,validation_full_replay=fullval,calibration_wake_s=wake_s,calibration_kernel_s=kernel_s.tolist(),validation_wake_s=va_wake,validation_kernel_s=va_times,mixed_replay_max_relative=float(relative.max()),benchmark=bench,npz_sha256=sha(npz),development_pass=val['pass_count']==len(va) and val['calm_pass_count']==val['calm_count'],training_approved=False)
    out['elapsed_s']=time.perf_counter()-start;a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print('Saved',a.output,flush=True)
if __name__=='__main__':main()
