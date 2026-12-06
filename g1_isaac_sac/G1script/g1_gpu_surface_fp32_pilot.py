#!/usr/bin/env python3
"""Step 62.2: FP32 GPU surface pilot, triangle-order experiment and diagnostic ablations. CPU wake maps; no training edits."""
import argparse, hashlib, io, json, tempfile, time, zipfile, importlib.util, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m

def flatten(trees, samples, names):
    """Preorder BVH with escape links; leaves use the original triangle IDs."""
    tri=[]; lo=[]; hi=[]; nodes=[]; order=[]; roots=[]; xs=[]; ns=[]; weights=[]; src=[]; owners=[]
    for b,name in enumerate(names):
        t,l,h,n,j=trees[name]; x,norm,w,s=samples[name]; nt=len(tri); nn=len(nodes); nj=len(order)
        roots.append(nn); tri.extend(t); lo.extend(l); hi.extend(h); order.extend(j+nt)
        escape=np.empty(len(n),np.int32)
        def visit(i, end):
            escape[i]=end; left,right,_,_=n[i]
            if left>=0:
                require(left==i+1 and right>left,'not preorder'); visit(left,right); visit(right,end)
        visit(0,len(n))
        for i,(left,right,start,count) in enumerate(n): nodes.append((int(escape[i])+nn, int(start)+nj, int(count)))
        xs.extend(x); ns.extend(norm); weights.extend(w); src.extend(s+nt); owners.extend(np.full(len(w),b,np.int32))
    out=dict(tri=np.asarray(tri,np.float64).reshape(-1,3),lo=np.asarray(lo,np.float64),hi=np.asarray(hi,np.float64),nodes=np.asarray(nodes,np.int32),order=np.asarray(order,np.int32),roots=np.asarray(roots+[len(nodes)],np.int32),x=np.asarray(xs,np.float64),normal=np.asarray(ns,np.float64),weight=np.asarray(weights,np.float64),source=np.asarray(src,np.int32),owner=np.asarray(owners,np.int32))
    require(len(out['x'])==len(out['source'])==len(out['owner']),'sample shape'); require(np.all(out['nodes'][:,0]>np.arange(len(nodes))),'invalid escape links')
    return out

def check_flatten(geo,trees,samples,names,ray):
    rng=np.random.default_rng(62); tri=geo['tri'].reshape(-1,3,3); checked=0; hits=0
    start=0
    for b,name in enumerate(names):
        t,lo,hi,nodes,order=trees[name]; x,normal,weight,source=samples[name]
        for j in rng.choice(len(weight),8,replace=False):
            direction=rng.normal(size=3); direction/=np.linalg.norm(direction); pos=x[j]+direction*1e-7
            original=bool(ray.blocked(pos,direction,source[j],t,lo,hi,nodes,order)); fsrc=int(geo['source'][start+j]); i=int(geo['roots'][b]); end=int(geo['roots'][b+1]); found=False
            while i<end and not found:
                escape,first,count=geo['nodes'][i]
                if not ray.hit_box(pos,direction,geo['lo'][i],geo['hi'][i]): i=int(escape);continue
                if count==0: i+=1;continue
                for f in geo['order'][first:first+count]:
                    if f==fsrc:continue
                    a=tri[f,0]; e1=tri[f,1]-a; e2=tri[f,2]-a; pp=np.cross(direction,e2); det=e1@pp
                    if abs(det)<1e-16:continue
                    ss=pos-a; u=ss@pp/det
                    if u< -1e-10 or u>1.+1e-10:continue
                    qq=np.cross(ss,e1); v=direction@qq/det
                    if v>=-1e-10 and u+v<=1.+1e-10 and e2@qq/det>1e-7: found=True;break
                i=int(escape)
            require(original==found,'flattened BVH traversal mismatch');checked+=1;hits+=int(found)
        start+=len(weight)
    require(start==len(geo['weight']) and 0<hits<checked,'insufficient traversal test coverage')
    return dict(rays_checked=checked,blocked_rays=hits,unblocked_rays=checked-hits,mismatches=0)

def state_for(cap,r):
    i,t,e,cond=(r[k] for k in ('case','frame','env','condition')); pre=f'case{i}_'; require(bool(cap[pre+'alive'][t,e]),'dead capture')
    p,q,c,v,w,u=[cap[pre+x][t,e].astype(float) for x in ('body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w','reference_wind_world_mps')]; o=cap[pre+'env_origins'][e].astype(float); anchor=p[0].copy(); p-=anchor;c-=anchor;o-=anchor
    return p,Rotation.from_quat(q).as_matrix(),c,v,w,u if cond=='captured' else np.zeros(3),o

def make_gpu():
    # FP32 candidate; accept only after numerical comparison with the FP64 pilot.
    @wp.func
    def intersects_box(x:wp.vec3,d:wp.vec3,lo:wp.vec3,hi:wp.vec3):
        a=wp.float32(0.0); z=wp.float32(1.0e30); ok=bool(True)
        for k in range(3):
            if wp.abs(d[k])<wp.float32(1.e-14):
                if x[k]<lo[k] or x[k]>hi[k]: ok=False
            else:
                q=(lo[k]-x[k])/d[k]; r=(hi[k]-x[k])/d[k]; a=wp.max(a,wp.min(q,r));z=wp.min(z,wp.max(q,r))
        return ok and z>=a
    @wp.func
    def blocked(x:wp.vec3,d:wp.vec3,source:int,root:int,end:int,tri:wp.array(dtype=wp.vec3),lo:wp.array(dtype=wp.vec3),hi:wp.array(dtype=wp.vec3),nodes:wp.array2d(dtype=wp.int32),order:wp.array(dtype=wp.int32)):
        i=int(root); found=bool(False)
        while i<end and not found:
            if not intersects_box(x,d,lo[i],hi[i]): i=nodes[i,0]
            elif nodes[i,2]==0: i=i+1
            else:
                for j in range(nodes[i,1],nodes[i,1]+nodes[i,2]):
                    f=order[j]
                    if f!=source:
                        a=tri[3*f]; e1=tri[3*f+1]-a; e2=tri[3*f+2]-a; pp=wp.cross(d,e2); det=wp.dot(e1,pp)
                        if wp.abs(det)>=wp.float32(1.e-16):
                            ss=x-a; u=wp.dot(ss,pp)/det
                            if u>=wp.float32(-1.e-10) and u<=wp.float32(1.0000000001):
                                qq=wp.cross(ss,e1); v=wp.dot(d,qq)/det
                                if v>=wp.float32(-1.e-10) and u+v<=wp.float32(1.0000000001) and wp.dot(e2,qq)/det>wp.float32(1.e-7): found=True
                i=nodes[i,0]
        return found
    @wp.kernel
    def compute(tri:wp.array(dtype=wp.vec3),lo:wp.array(dtype=wp.vec3),hi:wp.array(dtype=wp.vec3),nodes:wp.array2d(dtype=wp.int32),order:wp.array(dtype=wp.int32),roots:wp.array(dtype=wp.int32),x:wp.array(dtype=wp.vec3),normal:wp.array(dtype=wp.vec3),weight:wp.array(dtype=wp.float32),source:wp.array(dtype=wp.int32),owner:wp.array(dtype=wp.int32),P:wp.array(dtype=wp.vec3),R:wp.array(dtype=wp.mat33),C:wp.array(dtype=wp.vec3),V:wp.array(dtype=wp.vec3),W:wp.array(dtype=wp.vec3),U:wp.array(dtype=wp.vec3),O:wp.array(dtype=wp.vec3),B:wp.array(dtype=wp.mat33),lower:wp.array2d(dtype=wp.float32),depth:wp.array(dtype=wp.float32),width:wp.array(dtype=wp.float32),beta:wp.array(dtype=wp.float32),sizes:wp.array2d(dtype=wp.int32),ny:int,nz:int,nb:int,rec:wp.float32,shear:wp.float32,mode:int,out:wp.array2d(dtype=wp.float32),counts:wp.array2d(dtype=wp.int32)):
        e,j=wp.tid(); b=owner[j]; bi=e*nb+b; rot=R[bi]; n=rot*normal[j]; pt=P[bi]+rot*x[j]; arm=pt-C[bi]; vel=V[bi]+wp.cross(W[bi],arm)
        amb=U[e]*wp.pow(wp.max(pt[2]-O[e][2],wp.float32(.25))/wp.float32(10.0),shear)
        q=wp.transpose(B[e])*pt; gy=(q[1]-lower[e,0])/wp.float32(.0025)-wp.float32(.5); gz=(q[2]-lower[e,1])/wp.float32(.0025)-wp.float32(.5)
        iy=int(wp.floor(gy)); iz=int(wp.floor(gz)); fy=gy-wp.float32(iy); fz=gz-wp.float32(iz); best=wp.float32(0.0)
        if mode!=1 and beta[e]>wp.float32(0.0):
            for k in range(nb):
                if k!=b:
                    val=wp.float32(0.0)
                    for di in range(2):
                        for dj in range(2):
                            ii=iy+di; jj=iz+dj
                            if ii>=0 and jj>=0 and ii<sizes[e,0] and jj<sizes[e,1]:
                                dep=depth[((e*nb+k)*ny+ii)*nz+jj]
                                if wp.isfinite(dep):
                                    dist=q[0]-dep
                                    if dist>wp.float32(0.0):
                                        z=wp.clamp(dist/wp.max(wp.float32(.1)*width[k],wp.float32(1.e-5)),wp.float32(0.0),wp.float32(1.0)); a=wp.float32(1.0)-fy; c=wp.float32(1.0)-fz
                                        if di==1: a=fy
                                        if dj==1: c=fz
                                        val=val+a*c*z*z*(wp.float32(3.0)-wp.float32(2.0)*z)*wp.exp(-dist/(rec*width[k]))
                    best=wp.max(best,val)
        rel=amb-vel-beta[e]*best*(amb-V[e*nb]); inc=-wp.dot(rel,n)
        if inc>wp.float32(0.0):
            wp.atomic_add(counts,bi,0,1); d=-(wp.transpose(rot)*rel)/wp.length(rel)
            if mode!=2 and blocked(x[j]+d*wp.float32(1.e-7),d,source[j],roots[b],roots[b+1],tri,lo,hi,nodes,order): wp.atomic_add(counts,bi,1,1)
            else:
                f=-wp.float32(.5)*wp.float32(1.225)*weight[j]*inc*inc*n; m=wp.cross(arm,f)
                for k in range(3):
                    wp.atomic_add(out,bi,k,f[k]); wp.atomic_add(out,bi,k+3,m[k])
    return compute

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('archive','helper','dynamic-script','ray-script','reduced-script','paired-script','holdout','refinement','pilot','output'): ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--iterations',type=int,default=5);ap.add_argument('--cpu-check-only',action='store_true');a=ap.parse_args();require(not a.output.exists() and a.iterations>=1,'output exists or iterations invalid')
    old=json.loads(a.holdout.read_text()); ref=json.loads(a.refinement.read_text()); pilot=json.loads(a.pilot.read_text()); require(pilot['gpu_executed'] and pilot['parity_pass'] and pilot['accuracy_pass'] and pilot['calm_power_pass'] and pilot['script_sha256']=='610a47d763136fb894e66b384b56889e6738e4206bff5333ee3fae752e0db754' and pilot['holdout_sha256']==sha(a.holdout) and pilot['refinement_sha256']==sha(a.refinement) and pilot['source_hashes']==old['source_hashes'], 'FP64 baseline provenance mismatch');require(old['full_holdout_completed'] and ref['full_suite'] and len(ref['rows'])==8 and ref['summary']['65536']['passes']==16,'incomplete reference')
    require(sha(a.holdout)==ref['holdout_sha256'] and old['source_hashes']==ref['source_hashes'] and sha(a.helper)==old['source_hashes']['helper'] and sha(a.reduced_script)==old['reduced_sha256'] and sha(a.paired_script)==old['script_sha256'],'source mismatch')
    red=load('gpu_red',a.reduced_script);pair=load('gpu_pair',a.paired_script);h=load('gpu_helper',a.helper);ray=load('gpu_ray',a.ray_script);mod=load('gpu_dynamic',a.dynamic_script);require(sha(a.dynamic_script)==red.DYNAMIC_SHA,'dynamic source mismatch');k=red.kernel(h,ray)
    # The ray source is pinned independently from the archived experiment.
    require(sha(a.ray_script)=='8cc0f768f819877ca2e75b9e00b2762b16e51b8098b8a72979ff09ce805e29d2','ray source mismatch')
    with zipfile.ZipFile(a.archive) as z,tempfile.TemporaryDirectory() as tmp:
        require(z.testzip() is None,'archive CRC');data={key:z.read(f) for key,f in [('mesh','g1_mesh_audit_20261130_113428_339661.zip'),('wake','g1_wake_gpu_fixture.npz'),('capture','g1_aero_substeps_20261130_123850_726479.npz')]};require(all(hashlib.sha256(v).hexdigest()==old['source_hashes'][key] for key,v in data.items()),'archive member hash');p=Path(tmp)/'mesh.zip';p.write_bytes(data['mesh']);_,_,local,_=h.load(p)
        with np.load(io.BytesIO(data['wake']),allow_pickle=False) as q: fixture=dict(q)
        with np.load(io.BytesIO(data['capture']),allow_pickle=False) as q: cap=dict(q)
    names=list(fixture['body_names']); meta=json.loads(cap['metadata_json'].item()); require(names==ref['body_order'] and len(names)==30 and names[0]=='pelvis' and set(names)==set(local) and meta['quaternion_order']=='xyzw' and all(c['body_names']==names for c in meta['cases']),'body mapping'); width=fixture['width']; beta=float(fixture['beta']); rec=float(fixture['recovery']); trees={n:ray.tree(local[n]) for n in names}
    samples={n:pair.paired(red.samples,local[n],65536 if n=='torso_link' else 16384,2026+b)[0] for b,n in enumerate(names)}; geo=flatten(trees,samples,names); require(len(geo['weight'])==540672,'sampling budget'); print('Packed mesh and samples:',len(geo['tri'])//3,len(geo['weight']),flush=True); traversal=check_flatten(geo,trees,samples,names,ray);print('CPU traversal:',traversal,flush=True)
    # Sorting changes only sample execution order, not sample locations, areas or source IDs.
    perm=np.lexsort((geo['source'],geo['owner'])); sample_keys=('x','normal','weight','source','owner'); require(np.array_equal(np.sort(perm),np.arange(len(perm))), 'bad permutation'); require(np.array_equal(geo['owner'][perm],geo['owner']), 'body ranges changed');
    sorted_geo={**geo,**{n:geo[n][perm] for n in sample_keys}}; states=[]; setups=[]; cpu_setup_s=[]
    key=lambda r:tuple(r[x] for x in ('case','frame','env','condition'))
    require(list(map(key,old['rows']))==list(map(key,ref['rows']))==list(map(key,pilot['checks'])),'row alignment')
    for r in ref['rows']:
        st=state_for(cap,r); t=time.perf_counter(); setups.append(h.setup(local,names,*[st[j] for j in (0,1,2,3,5,6)],10.,.14,.25,.0025));cpu_setup_s.append(time.perf_counter()-t);states.append(st)
    F,M,d=red.run(k,trees,samples,names,states[0],width,setups[0],beta,rec); archive=ref['rows'][0]['seeds']['2026']['65536']['results']; err=max(np.max(abs(F-np.asarray(archive['link_force_n']))),np.max(abs(M-np.asarray(archive['link_com_moment_nm'])))); require(err<1e-9,'CPU reference replay failed');print('CPU replay max absolute component error:',err,flush=True)
    output=dict(note=__doc__,script_sha256=sha(__file__),source_hashes=old['source_hashes'],holdout_sha256=sha(a.holdout),refinement_sha256=sha(a.refinement),cpu_replay_max_abs=float(err),cpu_traversal=traversal,cpu_wake_setup_s=cpu_setup_s,samples_per_robot=len(geo['weight']),body_order=names,device=a.device,checks=[],timings=[],gpu_executed=False,pilot_sha256=sha(a.pilot),sample_permutation_verified=True,variants={})
    if not a.cpu_check_only:
        global wp
        import warp as wp
        wp.init(); require(wp.get_device(a.device).is_cuda,'CUDA device required'); kernel=make_gpu(); output['warp_version']=wp.__version__;output['device_name']=str(wp.get_device(a.device)); dev=a.device
        def arr(x,dtype): return wp.array(np.ascontiguousarray(x),dtype=dtype,device=dev)
        wd=arr(width.astype(np.float32),wp.float32)
        def upload_geometry(data):
            return [arr(data[n].astype(np.float32) if data[n].dtype.kind=='f' else data[n],dt) for n,dt in [('tri',wp.vec3),('lo',wp.vec3),('hi',wp.vec3),('nodes',wp.int32),('order',wp.int32),('roots',wp.int32),('x',wp.vec3),('normal',wp.vec3),('weight',wp.float32),('source',wp.int32),('owner',wp.int32)]]
        def prepare(ids,g):
            st=[states[i] for i in ids]; su=[setups[i] for i in ids]; E=len(ids); nb=len(names); ny=max(s[1].shape[1] for s in su);nz=max(s[1].shape[2] for s in su); require(ny<=1024 and nz<=1024,'wake grid too large');dep=np.full((E,nb,ny,nz),-np.inf,np.float32);sz=[];bb=[]
            for j,(B,d,l,speed) in enumerate(su):
                y,z=d.shape[1:];dep[j,:,:y,:z]=d;sz.append((y,z));f=np.clip(speed/.1,0,1);bb.append(beta*f*f*(3-2*f))
            P,R,C,V,W,U,O=[np.stack([s[j] for s in st]).astype(np.float32) for j in range(7)]
            args=[arr(P.reshape(-1,3),wp.vec3),arr(R.reshape(-1,3,3),wp.mat33),arr(C.reshape(-1,3),wp.vec3),arr(V.reshape(-1,3),wp.vec3),arr(W.reshape(-1,3),wp.vec3),arr(U,wp.vec3),arr(O,wp.vec3),arr(np.stack([s[0] for s in su]).astype(np.float32),wp.mat33),arr(np.stack([s[2] for s in su]).astype(np.float32),wp.float32),arr(dep.reshape(-1),wp.float32),wd,arr(np.array(bb,np.float32),wp.float32),arr(np.array(sz,np.int32),wp.int32),ny,nz,nb,float(rec),.14]
            out=wp.zeros((E*nb,6),dtype=wp.float32,device=dev);counts=wp.zeros((E*nb,2),dtype=wp.int32,device=dev)
            def run(mode=0):
                out.zero_();counts.zero_();wp.launch(kernel,dim=(E,len(geo['weight'])),inputs=g+args+[mode,out,counts],device=dev)
            return run,out,counts,dep.nbytes
        def measure(run,mode):
            run(mode);wp.synchronize_device(dev);times=[]
            for _ in range(a.iterations):
                t=time.perf_counter();run(mode);wp.synchronize_device(dev);times.append(1000*(time.perf_counter()-t))
            return dict(median_ms=float(np.median(times)),mean_ms=float(np.mean(times)),all_ms=times)
        for variant,data in [('original',geo),('triangle_order',sorted_geo)]:
            g=upload_geometry(data); checks=[];timings=[];batch_results={}
            for batch in (1,4,8):
                run,out,counts,mem=prepare(list(range(batch)),g)
                full=measure(run,0);val=out.numpy().reshape(batch,len(names),6).astype(float);ct=counts.numpy().reshape(batch,len(names),2);require(np.isfinite(val).all(),'nonfinite GPU result');batch_results[batch]=val.copy()
                # Diagnostic omissions are NOT valid models; never use their outputs for parity.
                skipwake=measure(run,1);skipray=measure(run,2)
                timings.append(dict(batch=batch,full=full,skip_wake_DIAGNOSTIC=skipwake,skip_ray_DIAGNOSTIC=skipray,robot_evals_per_s=batch*1000/full['median_ms'],wake_map_mib=mem/2**20,fp64_speedup=pilot['timings'][(1,4,8).index(batch)]['pressure_visibility_ms']/full['median_ms']))
                print(variant,batch,timings[-1],flush=True)
                if batch!=8:continue
                for i,r in enumerate(ref['rows']):
                    F,M=val[i,:,:3],val[i,:,3:];p,R,c,v,w,u,o=states[i];report=mod.report(F,M,c,p,o);cpu=r['seeds']['2026']['65536']['results'];base=pilot['checks'][i];parity=mod.compare(report,cpu);fp64=mod.compare(report,base['results']);accuracy=mod.compare(report,old['rows'][i]['reference28']);power=float(np.sum(F*v+M*w)); cp=r['seeds']['2026']['65536']['power_w'];record=dict(case=r['case'],frame=r['frame'],env=r['env'],condition=r['condition'],results=report,cpu_parity=parity,fp64_parity=fp64,reference28_comparison=accuracy,power_w=power,cpu_power_w=cp,active_samples=int(ct[i,:,0].sum()),hidden_samples=int(ct[i,:,1].sum()),active_count_difference=int(ct[i,:,0].sum())-base['active_samples'],hidden_count_difference=int(ct[i,:,1].sum())-base['hidden_samples'],parity_pass=all(x['relative']<=.01 for x in parity.values()) and all(x['relative']<=.01 for x in fp64.values()),accuracy_pass=all(x['relative']<=.05 for x in accuracy.values()),calm_power_pass=r['condition']!='calm' or power<=1e-9);checks.append(record);print(variant,key(r),record['parity_pass'],record['accuracy_pass'],flush=True)
            consistency=[]
            for batch in (1,4):
                for i in range(batch):
                    p,R,c,v,w,u,o=states[i];small=batch_results[batch][i];large=batch_results[8][i];cmp=mod.compare(mod.report(small[:,:3],small[:,3:],c,p,o),mod.report(large[:,:3],large[:,3:],c,p,o));consistency.append(dict(batch=batch,index=i,comparison=cmp,pass_1pct=all(x['relative']<=.01 for x in cmp.values())))
            output['variants'][variant]=dict(checks=checks,timings=timings,batch_consistency=consistency,pass_all=all(r['parity_pass'] and r['accuracy_pass'] and r['calm_power_pass'] for r in checks) and all(r['pass_1pct'] for r in consistency))
        output['gpu_executed']=True;output['any_variant_pass']=any(v['pass_all'] for v in output['variants'].values())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(output,f,indent=2,allow_nan=False)
    print('Saved',a.output,flush=True)
    if output['gpu_executed'] and not output['any_variant_pass']:raise SystemExit('Both FP32 variants failed numerical gate; diagnostics saved')
if __name__=='__main__':main()
