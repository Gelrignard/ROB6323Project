#!/usr/bin/env python3
"""Static uniform-flow load benchmark; no training, simulation steps, or source edits.
Uses the pinned Step96C GPU pipeline with an in-memory exposure of its existing
pressure-kernel shear and diagnostic-mode parameters. Reports model outputs,
not empirical calibration. Requires the original local geometry/fixture assets.
"""
import argparse, ast, csv, hashlib, json, math, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np

SOURCE_SHA='d5da70434cf4a40610f5a28c425fcd4387743f08b8f016cd55c23b4cbb63f8a0'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def pipeline_source(p):
    require(sha(p)==SOURCE_SHA,'Step96C source hash mismatch; no automatic patch')
    text=p.read_text()
    for old,new in [('def pressure(self,st,full=False):','def pressure(self,st,full=False,shear=.14,mode=0):'),('ny,nz,30,self.rec,.14]','ny,nz,30,self.rec,shear]'),('inputs=geom+args+[0,outw,counts]','inputs=geom+args+[mode,outw,counts]')]:
        require(text.count(old)==1,'Unexpected source anchor '+old);text=text.replace(old,new,1)
    compile(text,str(p),'exec')
    return text

def normalized_pose(P,R,C,O):
    P,R,C,O=[np.asarray(x,dtype=np.float64).copy() for x in (P,R,C,O)]
    require(P.shape==C.shape==(30,3) and R.shape==(30,3,3) and O.shape==(3,),'pose shape')
    require(all(np.isfinite(x).all() for x in (P,R,C,O)),'nonfinite pose')
    require(np.max(abs(R.transpose(0,2,1)@R-np.eye(3)))<1e-4 and np.min(np.linalg.det(R))>.999,'invalid rotation')
    yaw=math.atan2(R[0,1,0],R[0,0,0]);c,s=math.cos(yaw),math.sin(yaw);Q=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    anchor=np.array([P[0,0],P[0,1],O[2]])
    return (P-anchor)@Q.T, Q@R, (C-anchor)@Q.T

def capture_poses(path):
    with np.load(path,allow_pickle=False) as z:
        steps=z['step'];sub=z['substep'];ids=[]
        for target in (250,500,750):
            candidates=np.flatnonzero(sub==0);i=int(candidates[np.argmin(abs(steps[candidates]-target))]);ids.append(i)
        require(len(set(ids))==3,'capture has insufficient distinct gait states')
        return [(f'gait_step{int(steps[i])}_env0',*normalized_pose(z['P'][i,0],z['R'][i,0],z['C'][i,0],z['O'][i,0])) for i in ids]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--capture',type=Path);ap.add_argument('--device',default='cuda:0');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    source=a.root/'G1script/g1_step96c_mujoco_wind.py';text=pipeline_source(source)
    c=json.loads((a.prepared/'isaac_contract.json').read_text());m0=json.loads((a.prepared/'mujoco_model.json').read_text());xml=a.root/'robot_assets/g1.xml';require(sha(xml)==m0['xml_sha256'],'MJCF mismatch')
    require(len(c['body_names'])==30 and c['body_names'][0]=='pelvis','body order')
    if a.dry_run:
        if a.capture: print('Captured poses:',[p[0] for p in capture_poses(a.capture)])
        print('Source and MJCF hashes verified; in-memory adaptation compiles. CUDA execution not tested.');return
    import mujoco as mj
    import torch
    torch.set_num_threads(1)
    m=mj.MjModel.from_xml_path(str(xml));d=mj.MjData(m);mj.mj_resetData(m,d)
    require((m.nq,m.nv)==(36,35),'robot dimensions');free=np.flatnonzero(m.jnt_type==mj.mjtJoint.mjJNT_FREE);require(len(free)==1 and m.jnt_qposadr[free[0]]==0,'root address')
    d.qpos[:3]=c['init_state']['pos'];q=c['init_state']['rot'];d.qpos[3:7]=[q[3],*q[:3]]
    for n in c['joint_names']:
        j=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n);require(j>=0,n);d.qpos[m.jnt_qposadr[j]]=c['default_joint_pos'][n]
    d.qvel[:]=0.;mj.mj_forward(m,d)
    ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,n) for n in c['body_names']]);require(np.min(ids)>0 and len(set(ids))==30,'body map')
    poses=[('nominal_standing',*normalized_pose(d.xpos[ids],d.xmat[ids].reshape(30,3,3),d.xipos[ids],np.zeros(3)))]
    if a.capture:poses+=capture_poses(a.capture)
    ns={'__name__':'_static_load_pipeline','__file__':str(source)};exec(compile(text,str(source),'exec'),ns);pipe,hashes=ns['create_aero'](a.root,a.root/'G1script',c,a.device)
    out=a.root/'Research_evidence'/('Step100_static_load_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    variants=[('no_wake_no_self_visibility',0.,2),('self_visibility_only',0.,0),('wake_beta_0175',.175,0),('current_beta_035',.35,0),('wake_only',.35,2)]
    rows=[];forces=[];moments=[];checks=[]
    def measure(pose,heading,speed,beta,mode,full=True):
        _,P,R,C=pose;ang=math.radians(heading);direction=np.array([math.cos(ang),math.sin(ang),0.]);U=speed*direction
        state=tuple(torch.as_tensor(x[None],dtype=torch.float32,device=a.device).contiguous() for x in (P,R,C,np.zeros_like(P),np.zeros_like(P),U,np.zeros(3)))
        pipe.beta=beta;prepared=pipe.prepare(state);F,M=pipe.pressure(prepared,full=full,shear=0.,mode=mode);f=F[0].cpu().numpy().astype(float);mm=M[0].cpu().numpy().astype(float);require(np.isfinite(f).all() and np.isfinite(mm).all(),'nonfinite wrench');return f,mm,direction
    # At 20 m/s stationary, the frame direction is identical with or without shear;
    # speed fade is saturated even at 5 m/s. The actual pressure kernel uses shear=0.
    for pose in poses:
        for heading in range(0,360,15):
            for name,beta,mode in variants:
                f,mm,u=measure(pose,heading,20.,beta,mode);F=f.sum(0);T=(mm+np.cross(pose[3],f)).sum(0);along=float(F@u);overturn=float(np.linalg.norm(T[:2]));axis=np.cross(np.array([0.,0.,1.]),u);lever=float(T@axis/along) if abs(along)>1e-9 else float('nan')
                rows.append(dict(pose=pose[0],heading_flow_to_deg=heading,wind_from_deg=(heading+180)%360,speed_mps=20.,variant=name,beta=beta,self_visibility=mode!=2,force_x_n=F[0],force_y_n=F[1],force_z_n=F[2],drag_n=along,cda_m2=2*along/(1.225*400),moment_x_nm=T[0],moment_y_nm=T[1],moment_z_nm=T[2],overturning_nm=overturn,effective_overturning_lever_m=lever));forces.append(f);moments.append(mm)
                if name=='current_beta_035' and heading%90==0:
                    fa,ma,_=measure(pose,heading,20.,beta,mode,False)
                    check=dict(pose=pose[0],heading=heading,adaptive_force_relative=float(np.linalg.norm(fa-f)/max(np.linalg.norm(f),1e-12)),adaptive_com_moment_relative=float(np.linalg.norm(ma-mm)/max(np.linalg.norm(mm),1e-12)))
                    for speed in (5.,40.):
                        ff,tt,_=measure(pose,heading,speed,beta,mode);scale=(speed/20.)**2;check[f'force_scaling_rel_{speed:g}']=float(np.linalg.norm(ff-f*scale)/max(np.linalg.norm(f*scale),1e-12));check[f'moment_scaling_rel_{speed:g}']=float(np.linalg.norm(tt-mm*scale)/max(np.linalg.norm(mm*scale),1e-12))
                    checks.append(check)
            print(pose[0],heading,'deg complete',flush=True)
    with (out/'static_loads.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/'link_wrenches.npz',force=np.stack(forces),com_moment=np.stack(moments),body_names=np.array(c['body_names']),pose_names=np.array([p[0] for p in poses]),P=np.stack([p[1] for p in poses]),R=np.stack([p[2] for p in poses]),C=np.stack([p[3] for p in poses]))
    (out/'metadata.json').write_text(json.dumps(dict(note='Static model ablation, not calibrated CFD or experiment. Moment origin is ground beneath pelvis. Heading denotes flow-to direction; wind-from is opposite relative to +X. Uniform 20 m/s; actual 5/40 tests on cardinal headings only.',source_sha=sha(source),geometry_hashes=hashes,xml_sha=sha(xml),capture_sha=sha(a.capture) if a.capture else None,checks=checks,rows=len(rows)),indent=2))
    with zipfile.ZipFile(out/'Step100_static_load_review.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in ('static_loads.csv','link_wrenches.npz','metadata.json'):z.write(out/n,n)
    print('REVIEW:',out/'Step100_static_load_review.zip')
if __name__=='__main__':main()
