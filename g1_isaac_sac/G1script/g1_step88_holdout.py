#!/usr/bin/env python3
"""Step 88: matched independent Step 87 holdout; no training or automatic promotion."""
import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

EVAL_SOURCE = 'g1_step79_pi_authority.py'
EVAL_SHA = '159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49'
PARENT_REL = 'runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
PARENT_SHA = '42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
VERSIONS = dict(numpy='2.3.1',numba='0.64.0',torch='2.11.0+cu128',newton='1.5.2',scipy='1.17.0')
CANDIDATE_REL='runs/pure_sac/wind/20261204_082853_164960/sac_8192.pt'
CANDIDATE_SHA='70c3d1516ed54b1768b0639bee7315495d3ab8bddf6e29d0c71aea20addbaa34'
PLAN=dict(parent=PARENT_SHA,candidate=CANDIDATE_SHA,seeds=[208,209],no_pi_winds=[32,36],cascade_winds=[40,43],wind_mode='ou',longitudinal_scale=1.0,rollouts_per_screen=64,steps=1000,gate='positive pooled longitudinal gain; no per-seed longitudinal/cross/safety regression in no-PI; no per-seed strict/cross/safety regression in cascade',promotion='None; manual review')

def require(test,msg):
    if not test: raise RuntimeError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def replace(s,old,new):
    require(s.count(old)==1,'Unexpected source anchor: '+old)
    return s.replace(old,new,1)

def load_worker(path):
    name='_step87_'+path.stem
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m

def audit_function(m,limit):
    s=inspect.getsource(m.audit_screen)
    if limit==.35:
        s=replace(s,'max_correction=.25,','max_correction=.35,')
        s=replace(s,'<=.250001','<=.350001')
    ns=dict(vars(m));exec(compile(s,'<step87_raw_audit>','exec'),ns)
    return ns['audit_screen']

def compare(b,c):
    matched=b['initial_hash']==c['initial_hash'] and b['wind_hash']==c['wind_hash']
    return dict(matched=matched, strict_change=c['strict']-b['strict'],long_change=c['long']-b['long'],cross_change=c['cross']-b['cross'],fall_change=c['falls']-b['falls'],crossing_change=c['crossing']-b['crossing'],long_rmse_change=c['long_rmse']-b['long_rmse'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();require(not sys.flags.optimize,'Assertions must remain enabled')
    if a.dry_run: print(json.dumps(PLAN,indent=2));return
    root=a.root.resolve(); scripts=a.scripts.resolve();parent=root/PARENT_REL
    out=(a.output or root/'Shielding eval'/('Step88_holdout_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',plan=PLAN,campaign_sha=sha(__file__),records=[],comparisons=[],promotion='None')
    def save():
        tmp=out/'summary.tmp';tmp.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n');os.replace(tmp,out/'summary.json')
    def launch(cmd,log):
        require(shutil.disk_usage(out).free>=5*2**30,'Less than 5 GiB free disk space')
        print('RUN',log,flush=True)
        with log.open('x') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try: rc=proc.wait()
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
        require(rc==0,f'Worker exit {rc}; inspect {log}')
    try:
        save();shutil.copy2(__file__,out/Path(__file__).name)
        import numpy, numba, torch
        versions={k:md.version(k) for k in VERSIONS};state['versions']=versions
        require(versions==VERSIONS and torch.cuda.is_available(),'Core dependency or CUDA mismatch')
        (out/'dependencies.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in md.distributions() if d.metadata['Name']))+'\n')
        require(sha(parent)==PARENT_SHA,'Step 81 parent checkpoint mismatch')
        for name,h in [(EVAL_SOURCE,EVAL_SHA)]:
            require(sha(scripts/name)==h,'Source mismatch: '+name)
            shutil.copy2(scripts/name,out/name)
        ckpt=root/CANDIDATE_REL
        require(sha(ckpt)==CANDIDATE_SHA,'Step 87 candidate checkpoint mismatch')
        ew=out/EVAL_SOURCE
        em=load_worker(ew)
        ea=audit_function(em,.35)
        em.GAINS['walk']=(.75,.375)
        state.update(candidate=str(ckpt),candidate_sha=CANDIDATE_SHA);save()
        def evaluate(label,m,audit,source,source_sha,ckpt,ckpt_sha,gain,seed,lo,hi,mode,batch):
            folder=out/label;folder.mkdir();path=folder/'result.json';kp,ki=m.GAINS[gain]
            policy='parent' if ckpt_sha==PARENT_SHA else 'candidate';m.POLICIES[policy]=(str(ckpt),ckpt_sha)
            cmd=[sys.executable,str(source),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',ckpt_sha,'--seed',str(seed),'--num-envs','64','--steps','1000','--wind-speeds',str(lo),str(hi),'--wind-mode',mode,'--longitudinal-scale','1.0','--controller','no_pi' if gain=='off' else 'cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--wake-hz','500','--batch-limit',str(batch),'--output',str(path)]
            state['active_job']=label;save();start=time.monotonic()
            launch(cmd,folder/'run.log')
            r=audit(path,m.Job(policy,gain,seed,lo,hi,mode,1.),source_sha,require_video=False)
            d=json.loads(path.read_text());require(d['settings']['batch_limit']==batch,'Unexpected batch limit')
            r.update(label=label,wall_seconds=time.monotonic()-start)
            state['records'].append(r);save();print('DONE',label,r['strict'],'/64 falls',r['falls'],flush=True)
            return r
        for gain,lo,hi in [('off',32,36),('walk',40,43)]:
            kind='no_pi' if gain=='off' else 'cascade'
            for seed in (208,209):
                b=evaluate(f'parent_{kind}_{seed}',em,ea,ew,EVAL_SHA,parent,PARENT_SHA,gain,seed,lo,hi,'ou',32)
                c=evaluate(f'candidate_{kind}_{seed}',em,ea,ew,EVAL_SHA,ckpt,CANDIDATE_SHA,gain,seed,lo,hi,'ou',32)
                x=compare(b,c)
                require(x['matched'],'Initial-state or wind hash mismatch')
                state['comparisons'].append(dict(seed=seed,kind=kind,**x));save()
        off=[x for x in state['comparisons'] if x['kind']=='no_pi']
        on=[x for x in state['comparisons'] if x['kind']=='cascade']
        gate=(sum(x['long_change'] for x in off)>0
              and all(x['long_change']>=0 and x['cross_change']>=0 and x['fall_change']<=0 and x['crossing_change']<=0 for x in off)
              and all(x['strict_change']>=0 and x['cross_change']>=0 and x['fall_change']<=0 and x['crossing_change']<=0 for x in on))
        state.update(status='holdout_gate_pass' if gate else 'holdout_gate_not_met',holdout_gate=gate)
    except KeyboardInterrupt:
        state.update(status='interrupted');raise
    except BaseException as exc:
        state.update(status='error',error=repr(exc));raise
    finally:
        save();archive=out/'G1_step88_holdout_review.zip';temp=out/'review.tmp'
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'):z.write(f,f.relative_to(out))
        os.replace(temp,archive);print('STATUS:',state['status'],'\nREVIEW:',archive,flush=True)

if __name__=='__main__':main()
