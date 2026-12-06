#!/usr/bin/env python3
"""Device-side frame/bounds and dynamic wake-pressure pipeline benchmark. No project edits or training."""
import argparse,hashlib,json,struct,zipfile,time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from numba import njit
def vec(x, default): return np.array(default if x is None else x.split(),float)
def rot(x): return Rotation.from_quat(vec(x,[1,0,0,0])[[1,2,3,0]]).as_matrix()
def sha(b): return hashlib.sha256(b).hexdigest()

def load(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        m=json.loads(z.read('robot_assets/manifest.json')); xb=z.read('robot_assets/g1.xml'); assert sha(xb)==m['local_xml_sha256']
        root=ET.fromstring(xb); assets={x.get('name'):x for x in root.findall('./asset/mesh')}; local={}; seen=set(); dropped=0
        for b in root.findall('./worldbody//body'):
            name=b.get('name'); local[name]=[]
            for g in b.findall('geom'):
                if g.get('class')!='visual': continue
                p=vec(g.get('pos'),[0,0,0]); R=rot(g.get('quat')); kind=g.get('type','mesh'); sz=tuple(vec(g.get('size'),[])); mesh=g.get('mesh')
                key=(name,kind,mesh,tuple(p),tuple(R.round(12).ravel()),sz)
                if key in seen: continue
                seen.add(key)
                if kind=='mesh':
                    a=assets[mesh]; f=a.get('file'); raw=z.read('robot_assets/'+f); assert sha(raw)==m['mesh_sha256'][Path(f).name]
                    n=struct.unpack_from('<I',raw,80)[0]; assert len(raw)==84+50*n
                    dt=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]); t=np.frombuffer(raw,dt,offset=84)['v'].astype(float)*vec(a.get('scale'),[1,1,1]);
                    # Exact duplicate faces independent of cyclic order; retain original winding.
                    _,iv=np.unique(t.reshape(-1,3),axis=0,return_inverse=True); _,keep=np.unique(np.sort(iv.reshape(-1,3),axis=1),axis=0,return_index=True); dropped+=len(t)-len(keep); t=t[np.sort(keep)]
                elif kind=='cylinder':
                    r,h=sz; ang=np.arange(96)*2*np.pi/96; lo=np.column_stack((r*np.cos(ang),r*np.sin(ang),np.full(96,-h))); hi=lo.copy();hi[:,2]=h; a=np.roll(lo,-1,axis=0); c=np.roll(hi,-1,axis=0)
                    t=np.concatenate((np.stack((lo,a,c),1),np.stack((lo,c,hi),1),np.stack((np.tile([0,0,-h],(96,1)),a,lo),1),np.stack((np.tile([0,0,h],(96,1)),hi,c),1)))
                else: raise ValueError(kind)
                local[name].append(t@R.T+p)
        assert len(seen)==39 and len(local)==30
        return root,m,{k:np.concatenate(v) for k,v in local.items()},dropped

@njit(cache=False)
def raster(t,lo,h,ny,nz):
    depth=np.full((ny,nz),np.inf); ids=np.full((ny,nz),-1,np.int64)
    for k in range(len(t)):
        x0,y0,z0=t[k,0];x1,y1,z1=t[k,1];x2,y2,z2=t[k,2]
        a=y1-y0;b=y2-y0;c=z1-z0;d=z2-z0;det=a*d-b*c
        if abs(det)<1e-16:continue
        iy0=max(0,int(np.ceil((min(y0,y1,y2)-lo[0])/h-.5)));iy1=min(ny-1,int(np.floor((max(y0,y1,y2)-lo[0])/h-.5)))
        iz0=max(0,int(np.ceil((min(z0,z1,z2)-lo[1])/h-.5)));iz1=min(nz-1,int(np.floor((max(z0,z1,z2)-lo[1])/h-.5)))
        for i in range(iy0,iy1+1):
            y=lo[0]+(i+.5)*h-y0
            for j in range(iz0,iz1+1):
                z=lo[1]+(j+.5)*h-z0; u=(d*y-b*z)/det;v=(a*z-c*y)/det
                if u>=-1e-10 and v>=-1e-10 and u+v<=1+1e-10:
                    x=x0+u*(x1-x0)+v*(x2-x0)
                    if x<depth[i,j]:depth[i,j]=x;ids[i,j]=k
    return depth,ids

@njit
def smooth(x):
    x=min(1.,max(0.,x));return x*x*(3.-2.*x)

@njit
def deficit(x,y,z,b,depth,lo,h,width,beta,recovery):
    a=(y-lo[0])/h-.5; c=(z-lo[1])/h-.5
    i=int(np.floor(a)); j=int(np.floor(c)); a-=i;c-=j
    best=0.
    for k in range(len(width)):
        if k==b:continue
        val=0.
        for di in range(2):
            for dj in range(2):
                ii=i+di;jj=j+dj
                if ii<0 or jj<0 or ii>=depth.shape[1] or jj>=depth.shape[2]:continue
                d=depth[k,ii,jj]
                if not np.isfinite(d):continue
                s=x-d
                if s<=0:continue
                val+=(a if di else 1.-a)*(c if dj else 1.-c)*smooth(s/max(.1*width[k],1e-5))*np.exp(-s/(recovery*width[k]))
        best=max(best,val)
    return beta*best

@njit
def force_wake(panel,p,R,c,v,w,wind,o,rho,href,shear,hmin,cp,B,depth,lo,h,width,beta,recovery,frame):
    F=np.zeros((len(p),3));M=np.zeros_like(F); weighted=0.; totalarea=0.
    for row in panel:
        b=int(row[0]); x,y,z=row[1:4]; nx,ny,nz=row[4:7]; A=row[7];r=R[b]
        pt=p[b]+r@np.array([x,y,z]); n=r@np.array([nx,ny,nz]); arm=pt-c[b]
        s=(max(pt[2]-o[2],hmin)/href)**shear
        ambient=wind*s; rel=ambient-v[b]-np.cross(w[b],arm)
        point=pt@B
        d=deficit(point[0],point[1],point[2],b,depth,lo,h,width,beta,recovery) if beta>0 else 0.
        rel-=d*(ambient-frame)
        inc=max(0.,-np.dot(rel,n));f=-.5*rho*cp*A*inc*inc*n
        F[b]+=f;M[b]+=np.cross(arm,f);weighted+=A*d;totalarea+=A
    return F,M,weighted/totalarea

def setup(local,names,p,R,c,v,wind,o,href,shear,hmin,h):
    # Common translational frame, direction sampled at pelvis height.
    flow=wind*(max(p[0,2]-o[2],hmin)/href)**shear-v[0]
    speed=np.linalg.norm(flow)
    if speed<1e-8: flow=np.array([1.,0,0])
    else:flow/=speed
    axis=np.array([0.,0,1.]) if abs(flow[2])<.95 else np.array([0.,1.,0.])
    side=np.cross(axis,flow);side/=np.linalg.norm(side); B=np.stack((flow,side,np.cross(flow,side)),axis=1)
    world=[(local[n]@R[i].T+p[i])@B for i,n in enumerate(names)]
    lo=np.min([t[:,:,1:].min(axis=(0,1)) for t in world],axis=0)-2*h
    hi=np.max([t[:,:,1:].max(axis=(0,1)) for t in world],axis=0)+2*h
    ny,nz=np.ceil((hi-lo)/h).astype(int);maps=[]
    for t in world:
        t=t.copy();t[:,:,0]*=-1
        d,_=raster(t,lo,h,ny,nz);maps.append(-d)
    return B,np.stack(maps),lo,speed

def metrics(F,M,G,N,c,origin):
    m=M+np.cross(c-origin,F);n=N+np.cross(c-origin,G)
    norm=lambda a:np.linalg.norm(a)
    f=norm(F.sum(0));mm=norm(m.sum(0));df=norm((G-F).sum(0));dm=norm((n-m).sum(0))
    return dict(force_error=df/max(f,1e-12),moment_error=dm/max(mm,1e-12),force_abs_n=df,moment_abs_nm=dm,body_force_error=np.linalg.norm(G-F,axis=1).sum()/max(np.linalg.norm(F,axis=1).sum(),1e-12),body_ground_moment_error=np.linalg.norm(n-m,axis=1).sum()/max(np.linalg.norm(m,axis=1).sum(),1e-12))


def frames(rows,hv,hb,h):
    P,R,C,V,W,U,O=[np.stack([r[j] for r in rows]) for j in range(7)]
    anchor=P[:,:1].copy();P-=anchor;C-=anchor;O-=anchor[:,0]
    flow=U*(np.maximum(P[:,0,2]-O[:,2],.25)/10.)[:,None]**.14-V[:,0]
    speed=np.linalg.norm(flow,axis=1);flow=np.divide(flow,speed[:,None],out=np.tile([1.,0.,0.],(len(P),1)),where=speed[:,None]>=1e-8)
    axis=np.tile([0.,0.,1.],(len(P),1));axis[np.abs(flow[:,2])>=.95]=[0.,1.,0.]
    side=np.cross(axis,flow);side/=np.linalg.norm(side,axis=1)[:,None];B=np.stack((flow,side,np.cross(flow,side)),axis=2)
    lo=[];size=[]
    for p,r,b in zip(P,R,B):
        pts=(np.einsum('hij,hj->hi',r[hb],hv)+p[hb])@b;l=pts[:,1:].min(0)-2*h;u=pts[:,1:].max(0)+2*h;lo.append(l);size.append(np.ceil((u-l)/h).astype(np.int32))
    return P,R,C,V,W,U,O,B,np.array(lo),np.array(size),speed

def cpu_reference(local,names,row,h):
    p,R,c,v,w,u,o=[x.copy() for x in row];anchor=p[0].copy();p-=anchor;c-=anchor;o-=anchor
    return setup(local,names,p,R,c,v,u,o,10.,.14,.25,h)


import torch

def grouped_hulls(hv,hb,device):
    buckets={}
    for i in range(30):
        v=hv[hb==i];k=1<<(len(v)-1).bit_length();buckets.setdefault(k,[]).append((i,v))
    return [(torch.tensor([i for i,v in items],device=device,dtype=torch.long),torch.as_tensor(np.stack([np.pad(v,((0,k-len(v)),(0,0)),mode='edge') for i,v in items]),device=device,dtype=torch.float32).transpose(-1,-2).contiguous()) for k,items in buckets.items()]

def gpu_frames(state,groups,h):
    P,R,C,V,W,U,O=state;anchor=P[:,:1];P=P-anchor;C=C-anchor;O=O-anchor[:,0]
    flow=U*((P[:,0,2]-O[:,2]).clamp_min(.25)/10.).pow(.14)[:,None]-V[:,0]
    speed=torch.linalg.vector_norm(flow,dim=-1);flow=torch.where(speed[:,None]>=1e-8,flow/speed[:,None].clamp_min(1e-8),flow.new_tensor([1.,0.,0.]))
    axis=torch.zeros_like(flow);axis[:,2]=(flow[:,2].abs()<.95).to(P.dtype);axis[:,1]=1-axis[:,2]
    side=torch.cross(axis,flow,dim=-1);side=side/torch.linalg.vector_norm(side,dim=-1,keepdim=True);B=torch.stack((flow,side,torch.cross(flow,side,dim=-1)),dim=-1)
    A=B.transpose(1,2)[:,None]@R;T=P@B;mins=[];maxs=[]
    for ids,verts in groups:
        yz=A[:,ids,1:,:]@verts[None]+T[:,ids,1:,None];mins.append(yz.amin(-1).amin(1));maxs.append(yz.amax(-1).amax(1))
    lo=torch.stack(mins).amin(0)-2*h;hi=torch.stack(maxs).amax(0)+2*h;sizes=torch.ceil((hi-lo)/h).to(torch.int32)
    return P,R,C,V,W,U,O,B,lo,sizes,speed

def wake_lookup(st,depth,idx,local,width,beta,recovery,h,fn,blocks,offsets):
    P,R,C,V,W,U,O,B,lo,sizes,speed=st;x=P[:,idx]+(R[:,idx]@local[None,:,:,None]).squeeze(-1);q=x@B
    grid=(q[...,1:]-lo[:,None,:])/h-.5;floor=grid.floor();ij=floor.long();frac=grid-floor
    ij=ij[:,:,None,:]+offsets[None,None,:,:];iy,iz=ij.unbind(-1);ny,nz=depth.shape[-2:]
    valid=(iy>=0)&(iy<sizes[:,None,None,0])&(iz>=0)&(iz<sizes[:,None,None,1]);iy=iy.clamp(0,ny-1).contiguous();iz=iz.clamp(0,nz-1).contiguous()
    fy,fz=frac.unbind(-1);weights=torch.stack(((1-fy)*(1-fz),(1-fy)*fz,fy*(1-fz),fy*fz),dim=-1);qx=q[...,0].contiguous();sid=torch.arange(len(P),device=P.device);best=torch.zeros_like(qx)
    for ks in blocks:best=torch.maximum(best,fn(depth,sid,ks,idx,width,qx,iy,iz,valid,weights,recovery))
    fade=(speed/.1).clamp(0,1);fade=fade*fade*(3-2*fade);return best*beta*fade[:,None]

def wake_chunk(depth, sid, ks, idx, width, qx, iy, iz, valid, weights, recovery):
    wid=width[ks][None,:,None]
    val=torch.zeros_like(qx[:,None,:]+wid)
    for j in range(4):
        dep=depth[sid[:,None,None],ks[None,:,None],iy[:,None,:,j],iz[:,None,:,j]]
        ok=torch.isfinite(dep)&valid[:,None,:,j]
        s=(qx[:,None,:]-torch.where(ok,dep,qx[:,None,:])).clamp_min(0)
        ramp=(s/(.1*wid).clamp_min(1e-5)).clamp(0,1)
        ramp=ramp*ramp*(3-2*ramp)
        val=val+weights[:,None,:,j]*ramp*torch.exp(-s/(recovery*wid))*ok
    return val.masked_fill(ks[None,:,None]==idx[None,None,:],0).amax(dim=1)

def pressure(p,R,c,v,w,u,o,d,idx,local,normal,area):
    rot=R[:,idx]; x=p[:,idx]+(rot@local[None,:,:,None]).squeeze(-1);n=(rot@normal[None,:,:,None]).squeeze(-1);arm=x-c[:,idx]
    ambient=u[:,None,:]*((x[...,2]-o[:,None,2]).clamp_min(.25)/10.).pow(.14)[...,None]
    rel=ambient-v[:,idx]-torch.cross(w[:,idx],arm,dim=-1)-d[...,None]*(ambient-v[:,:1])
    f=-.5*1.225*(-(rel*n).sum(-1)).clamp_min(0).square()[...,None]*area[None,:,None]*n;m=torch.cross(arm,f,dim=-1)
    F=torch.zeros_like(p);M=torch.zeros_like(p);return F.index_add_(1,idx,f),M.index_add_(1,idx,m)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--fixture',type=Path,required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--batches',nargs='+',type=int,default=[16,64,256]);ap.add_argument('--iterations',type=int,default=5);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--mode',choices=['eager','compiled'],default='compiled');args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if min(args.batches+[args.iterations])<1 or max(args.batches)>256:raise ValueError('Batch 1..256; positive iterations')
    _,m,local,_=load(args.archive);z=dict(np.load(args.fixture,allow_pickle=False));a=dict(np.load(args.capture,allow_pickle=False));meta=json.loads(a['metadata_json'].item());names=list(z['body_names']);h=float(z['pixel_m']);beta=float(z['beta']);recovery=float(z['recovery']);assert len(names)==30 and names[0]=='pelvis' and set(names)==set(local)
    with zipfile.ZipFile(args.archive) as f:
        assert sha(f.read('robot_assets/g1.xml'))==meta['xml_sha256'];assert sha(f.read('robot_assets/manifest.json'))==meta['manifest_sha256']
    assert sha(args.fixture.read_bytes())=='44db8c2981bf2780e058a96df69644d512c6b3f2b63a1bd2c1d53c015802a8cf'
    assert sha(args.archive.read_bytes())=='acb7f94bc776e93a7a28758593b56e61f9d955457726b906d906e88dcfb51c24';assert sha(args.capture.read_bytes())=='2ce3ba646feb4e33e2ececd1c35248206df5e812a2084f5b116377b34ee5d40b';assert meta['quaternion_order']=='xyzw';assert len(meta['cases'])==4
    hv=[];hb=[];choices=[]
    for i,n in enumerate(names):
        v=np.unique(local[n].reshape(-1,3),axis=0);v=v[ConvexHull(v).vertices];hv.append(v);hb.extend([i]*len(v))
    hv=np.concatenate(hv);hb=np.array(hb);tri=np.concatenate([local[n] for n in names]);tb=np.repeat(np.arange(30),[len(local[n]) for n in names]).astype(np.int32)
    for i,case in enumerate(meta['cases']):
        assert case['body_names']==names;assert [case[k] for k in ('wind_rho','wind_reference_height_m','wind_shear_exponent','wind_shear_min_height_m','wind_pressure_coefficient')]==[1.225,10.,.14,.25,1.]
        ix=np.argwhere(a[f'case{i}_alive']);assert len(ix)>=64;choices.append(ix[np.linspace(0,len(ix)-1,64,dtype=int)])
    rows=[]
    for j in range(64):
        for i in range(4):
            t,e=choices[i][j];k=f'case{i}_';p,q,c,v,w,u=[a[k+n][t,e].astype(float) for n in ('body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w','reference_wind_world_mps')];rows.append((p,Rotation.from_quat(q).as_matrix(),c,v,w,u,a[k+'env_origins'][e].astype(float)))
    # Validate frame/bounds construction independently against full-triangle setup on eight fresh poses.
    indices=[32,61,94,127,160,189,222,247];test=[rows[i] for i in indices];state=frames(test,hv,hb,h);refs=[];checks=[]
    for i,r in enumerate(test):
        B,d,lo,speed=cpu_reference(local,names,r,h);assert np.max(abs(B-state[7][i]))<1e-12 and np.max(abs(lo-state[8][i]))<1e-10;assert tuple(state[9][i])==d.shape[1:];refs.append(d);checks.append(dict(index=indices[i],grid=list(d.shape[1:])))
    # Reproduce prior frozen map using exact archive and original fixture pose, using archived depth maps.
    for i in [0,5,10,15]:
        r=tuple(z[k][i] for k in ('p','R','c','v','w','u','o'));B,d,lo,speed=cpu_reference(local,names,r,h);ref=z['depth'][i,:,:d.shape[1],:d.shape[2]];mask=np.isfinite(d);assert np.array_equal(mask,np.isfinite(ref));assert np.max(abs(d[mask]-ref[mask]))<1e-6
    print('CPU frame/reference checks passed:',len(checks),'fresh poses, 4 original maps',flush=True)
    out=dict(note='Exact full triangle raster, independent map for every captured pose. CPU frame/bounds preparation timed separately; CUDA raster includes allocation/fill, transforms and synchronization. No lookup, pressure, solver or training timing.',archive_sha256=sha(args.archive.read_bytes()),capture_sha256=sha(args.capture.read_bytes()),fixture_sha256=sha(args.fixture.read_bytes()),triangles=len(tri),hull_vertices=len(hv),pixel_m=h,cpu_checks=checks,results=[])
    if args.device!='cpu':
        global wp
        import warp as wp
        wp.init();device=torch.device(args.device);wd=str(device);torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False
        @wp.kernel
        def raster_gpu(tris:wp.array(dtype=wp.vec3), owners:wp.array(dtype=wp.int32), A:wp.array(dtype=wp.mat33), T:wp.array(dtype=wp.vec3), lower:wp.array(dtype=wp.vec2), sizes:wp.array(dtype=wp.vec2i), depth:wp.array(dtype=wp.float32), ny:int,nz:int,h:float):
            e,k=wp.tid();b=owners[k];bi=e*30+b
            p0=A[bi]*tris[k*3]+T[bi];p1=A[bi]*tris[k*3+1]+T[bi];p2=A[bi]*tris[k*3+2]+T[bi];lo=lower[e];sz=sizes[e]
            aa=p1[1]-p0[1];bb=p2[1]-p0[1];cc=p1[2]-p0[2];dd=p2[2]-p0[2];det=aa*dd-bb*cc
            if wp.abs(det)>1.0e-16:
                iy0=wp.max(0,int(wp.ceil((wp.min(p0[1],wp.min(p1[1],p2[1]))-lo[0])/h-0.5)));iy1=wp.min(sz[0]-1,int(wp.floor((wp.max(p0[1],wp.max(p1[1],p2[1]))-lo[0])/h-0.5)))
                iz0=wp.max(0,int(wp.ceil((wp.min(p0[2],wp.min(p1[2],p2[2]))-lo[1])/h-0.5)));iz1=wp.min(sz[1]-1,int(wp.floor((wp.max(p0[2],wp.max(p1[2],p2[2]))-lo[1])/h-0.5)))
                for i in range(iy0,iy1+1):
                    y=lo[0]+(float(i)+0.5)*h-p0[1]
                    for j in range(iz0,iz1+1):
                        zz=lo[1]+(float(j)+0.5)*h-p0[2];u=(dd*y-bb*zz)/det;v=(aa*zz-cc*y)/det
                        if u>=-1.0e-6 and v>=-1.0e-6 and u+v<=1.000001:
                            x=p0[0]+u*(p1[0]-p0[0])+v*(p2[0]-p0[0]);wp.atomic_max(depth,(bi*ny+i)*nz+j,x)
        def t(x,dtype=torch.float32):return torch.as_tensor(x,device=device,dtype=dtype).contiguous()
        tr=t(tri.reshape(-1,3));owners=t(tb,torch.int32);trw=wp.from_torch(tr,dtype=wp.vec3);ow=wp.from_torch(owners,dtype=wp.int32)
        def gpu(st):
            p,R,_,_,_,_,_,B,lo,sizes,_=st;E=len(p);ny,nz=map(int,sizes.amax(0).tolist());assert 0<ny<=1024 and 0<nz<=1024;pt,rt,bt,lt,sz=p,R,B,lo,sizes
            A=(bt.transpose(1,2)[:,None]@rt).reshape(-1,3,3).contiguous();T=(pt@bt).reshape(-1,3).contiguous();d=torch.full((E,30,ny,nz),-torch.inf,device=device);torch.cuda.synchronize(device)
            wp.launch(raster_gpu,dim=(E,len(tri)),inputs=[trw,ow,wp.from_torch(A,dtype=wp.mat33),wp.from_torch(T,dtype=wp.vec3),wp.from_torch(lt,dtype=wp.vec2),wp.from_torch(sz,dtype=wp.vec2i),wp.from_torch(d.reshape(-1),dtype=wp.float32),ny,nz,h],device=wd);wp.synchronize_device(wd);return d
        groups=grouped_hulls(hv,hb,device);allstate=tuple(t(np.stack([r[j] for r in rows])) for j in range(7));panel=z['panel_very_coarse'];idx=t(panel[:,0],torch.long);lp=t(panel[:,1:4]);normal=t(panel[:,4:7]);area=t(panel[:,7]);width=t(z['width']);blocks=[torch.arange(i,i+3,device=device) for i in range(0,30,3)];offsets=t([[0,0],[0,1],[1,0],[1,1]],torch.long)
        fn=torch.compile(wake_chunk,fullgraph=True,dynamic=False) if args.mode=='compiled' else wake_chunk
        def wake(st,d):return wake_lookup(st,d,idx,lp,width,beta,recovery,h,fn,blocks,offsets)
        def press(st,D):return pressure(*st[:7],D,idx,lp,normal,area)
        gs=gpu_frames(tuple(x[indices] for x in allstate),groups,h);d=gpu(gs);D=wake(gs,d);F,M=press(gs,D);F0,M0=press(gs,torch.zeros_like(D));got=d.cpu().numpy();ff,mm,ff0,mm0,dd=[x.cpu().numpy().astype(float) for x in (F,M,F0,M0,D)];gn=[x.cpu().numpy().astype(float) for x in gs];errors=[]
        for i,ref in enumerate(refs):
            p,R,c,v,w,u,o,B,lo,_,speed=[q[i] for q in state];common=(panel,p,R,c,v,w,u,o,1.225,10.,.14,.25,1.,B);suffix=(lo,h,z['width'],beta*smooth(speed/.1),recovery,v[0]);F,M,D=force_wake(*common,ref,*suffix);F0,M0,_=force_wake(*common,ref,lo,h,z['width'],0.,recovery,v[0]);origin=p[0].copy();origin[2]=o[2];err=metrics(F,M,ff[i],mm[i],c,origin);err0=metrics(F0,M0,ff0[i],mm0[i],c,origin)
            size_match=tuple(gn[9][i].astype(int))==ref.shape[1:];d=got[i,:,:ref.shape[1],:ref.shape[2]];mask=np.isfinite(ref);gmask=np.isfinite(d)
            if d.shape!=ref.shape:raise ValueError('GPU grid smaller than reference')
            both=mask&gmask;err.update(index=indices[i],size_match=size_match,basis_max_abs=float(np.max(abs(gn[7][i]-B))),lower_max_abs_m=float(np.max(abs(gn[8][i]-lo))),coverage_mismatch_fraction=float(np.count_nonzero(mask!=gmask)/max(1,np.count_nonzero(mask|gmask))),depth_max_abs_m=float(np.max(abs(d[both]-ref[both]))) if both.any() else None,mean_deficit_abs_error=float(abs(D-dd[i]@panel[:,7]/panel[:,7].sum())),disabled_body_force_error=err0['body_force_error'],disabled_body_moment_error=err0['body_ground_moment_error'])
            err['pass']=bool(size_match and err['basis_max_abs']<2e-6 and err['lower_max_abs_m']<2e-6 and err['coverage_mismatch_fraction']<=.01 and max(err[k] for k in ('force_error','moment_error','body_force_error','body_ground_moment_error','disabled_body_force_error','disabled_body_moment_error'))<=.01 and err['mean_deficit_abs_error']<1e-3 and np.isfinite(dd[i]).all() and dd[i].min()>=0 and dd[i].max()<=beta+1e-6);errors.append(err);print('GPU check',indices[i],err['pass'],flush=True)
        del gs,d,D,F,M,F0,M0,got,ff,mm,ff0,mm0,dd,gn
        out['gpu_reference_checks']=errors;out['pass_numerical']=all(r['pass'] for r in errors)
        out['note']='Device frame/bounds, unique fresh full-mesh raster, wake lookup and pressure. Preloaded captured states and precomputed rotation matrices; excludes simulator, quaternion conversion and SAC. Hybrid estimate adds one cached pressure call to one complete refresh.';out['mode']=args.mode
        def sync():torch.cuda.synchronize(device)
        def timed(call):
            sync();start=time.perf_counter()
            for _ in range(args.iterations):res=call();del res
            sync();return 1000*(time.perf_counter()-start)/args.iterations
        if out['pass_numerical']:
            for batch in args.batches:
                try:
                    inp=tuple(x[:batch] for x in allstate)
                    def refresh():
                        q=gpu_frames(inp,groups,h);maps=gpu(q);df=wake(q,maps);del maps;return press(q,df)
                    sync();start=time.perf_counter();refresh();refresh();sync();warm=time.perf_counter()-start
                    q=gpu_frames(inp,groups,h);maps=gpu(q);df=wake(q,maps);map_mib=maps.numel()*4/2**20
                    row=dict(batch=batch,warmup_s=warm,gpu_frame_bounds_ms=timed(lambda:gpu_frames(inp,groups,h)),cuda_fresh_raster_ms=timed(lambda:gpu(q)),wake_lookup_ms=timed(lambda:wake(q,maps)),cached_pressure_ms=timed(lambda:press(q,df)),map_mib=map_mib)
                    del q,maps,df;sync();torch.cuda.reset_peak_memory_stats(device);base=torch.cuda.memory_allocated(device);row['combined_refresh_pressure_ms']=timed(refresh);row['additional_peak_torch_allocated_mib']=(torch.cuda.max_memory_allocated(device)-base)/2**20;row['estimated_hybrid_ms_per_control_step']=row['combined_refresh_pressure_ms']+row['cached_pressure_ms'];out['results'].append(row);print(row,flush=True)
                except Exception as e:out['results'].append(dict(batch=batch,error=repr(e)));print(repr(e),flush=True)
    else:out['note']+=' CPU-only validation; GPU untested.'
    with args.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    if args.device!='cpu' and (not out['pass_numerical'] or any('error' in r for r in out['results'])):raise SystemExit('GPU audit failed')
if __name__=='__main__':main()
