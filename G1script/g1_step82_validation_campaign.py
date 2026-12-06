#!/usr/bin/env python3
"""Step 82: gated frozen-policy validation. No training or checkpoint promotion."""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

CKPT_REL = 'runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
CKPT_SHA = '42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
JOBS = [
    dict(name='82A_retention', worker='g1_overnight_74_3.py', sha='cdd59f26aeb31a174ff23ab586d764071eeb3f5d459923b1477b5fb5eae70fbb', seed=320, low=0, high=10, mode='sinusoid', scale=1., kp=.25, ki=.125, limit=.25, batch=64),
    dict(name='82B_OU_holdout', worker='g1_step79_pi_authority.py', sha='159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49', seed=95, low=30, high=36, mode='ou', scale=1.35, kp=.75, ki=.375, limit=.35, batch=32),
]

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def require(ok, message):
    if not ok: raise RuntimeError(message)

def load_worker(path):
    spec=importlib.util.spec_from_file_location('_step82_'+path.stem,path)
    m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m)
    return m

def prepare_audit(m, job):
    # Reuse the verified worker's independent raw-array audit, not its legacy
    # campaign selection logic. Adjust only the two correction-limit checks.
    m.POLICIES['step81']=(CKPT_REL,CKPT_SHA)
    m.GAINS['step82']=(job['kp'],job['ki'])
    source=inspect.getsource(m.audit_screen)
    if job['limit']==.35:
        for old,new in [('max_correction=.25,','max_correction=.35,'),('<=.250001','<=.350001')]:
            require(source.count(old)==1,'Unexpected legacy audit anchor: '+old)
            source=source.replace(old,new,1)
    ns=dict(vars(m)); exec(compile(source,'<step82_offline_audit>','exec'),ns)
    return ns['audit_screen'],m.Job('step81','step82',job['seed'],job['low'],job['high'],job['mode'],job['scale'])

def gate(r, name):
    safety=r['falls']==0 and r['crossing']==0 and r['survived']==64
    eligible=safety and r['long']>=30 and r['cross']==32
    full=eligible and r['full_gate'] and r['strict']==64
    return dict(safety=safety,eligible=eligible,full=full,passed=full and (name!='82A_retention' or r['rmse']<=.1278))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); require(not sys.flags.optimize,'Assertions must remain enabled')
    if a.dry_run:
        print(json.dumps(JOBS,indent=2)); return
    root=a.root.resolve(); scripts=a.scripts.resolve(); ckpt=root/CKPT_REL
    out=(a.output or root/'Shielding eval'/('Step82_validation_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    state={'status':'running','checkpoint':str(ckpt),'checkpoint_sha256':CKPT_SHA,'campaign_sha256':digest(Path(__file__)),'jobs':JOBS,'records':[], 'promotion':'None; manual review required'}
    def save():
        temp=out/'summary.tmp'; temp.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n'); os.replace(temp,out/'summary.json')
    def launch(cmd,log):
        print('RUN:',log,flush=True)
        with log.open('x') as f:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            try:
                for line in proc.stdout:
                    f.write(line); f.flush(); print(line,end='',flush=True)
                rc=proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=20)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                raise
        require(rc==0,f'Worker failed ({rc}): {log}')
    try:
        save()
        import numpy as np, numba, torch, importlib.metadata as md
        require(np.__version__=='2.3.1' and torch.cuda.is_available(),'Unexpected NumPy or missing CUDA')
        state['versions']={k:md.version(k) for k in ('numpy','numba','torch','newton','scipy')}
        # Complete installed package snapshot without synchronizing or installing packages.
        (out/'dependencies.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata['Name']))+'\n')
        require(digest(ckpt)==CKPT_SHA,'Checkpoint hash mismatch')
        prepared=[]
        for j in JOBS:
            w=scripts/j['worker']; require(digest(w)==j['sha'],'Evaluator hash mismatch: '+str(w))
            m=load_worker(w); audit,job=prepare_audit(m,j); prepared.append((j,w,audit,job))
            shutil.copy2(w,out/w.name)
        shutil.copy2(Path(__file__),out/'g1_step82_validation_campaign.py')
        for j,w,audit,job in prepared:
            require(shutil.disk_usage(out).free>=3*2**30,'Less than 3 GiB free disk space')
            folder=out/j['name']; folder.mkdir(); path=folder/'result.json'
            cmd=[sys.executable,str(w),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',CKPT_SHA,'--seed',str(j['seed']),'--num-envs','64','--steps','1000','--wind-speeds',str(j['low']),str(j['high']),'--wind-mode',j['mode'],'--longitudinal-scale',str(j['scale']),'--controller','cascade','--pi-kp',str(j['kp']),'--pi-ki',str(j['ki']),'--wake-hz','500','--batch-limit',str(j['batch']),'--output',str(path)]
            state['active_job']=j['name'];save(); start=time.monotonic()
            launch(cmd,folder/'run.log')
            r=audit(path,job,j['sha'],require_video=False)
            d=json.loads(path.read_text()); require(d['settings']['batch_limit']==j['batch'],'Unexpected batch limit')
            # Recalculate command extrapolation using Step 81's actual range.
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
                q=z['conditions']; cmd=z['control_command_used'][:,:,0]; active=z['control_pi_active'].reshape(1000,64).astype(bool)
                rr=[]
                for speed,heading in sorted(set(tuple(x[:2]) for x in q)):
                    mask=active & ((q[:,0]==speed)&(q[:,1]==heading))[None,:]
                    require(mask.any(),'Missing PI samples')
                    v=cmd[mask]; rr.append(dict(wind_mps=float(speed),heading_deg=float(heading),samples=int(v.size),outside_step81_range_pct=float(100*((v<.15)|(v>.80)).mean())))
            (folder/'step81_command_range.json').write_text(json.dumps(rr,indent=2)+'\n')
            g=gate(r,j['name']); state['records'].append(dict(name=j['name'],**r,gates=g,wall_seconds=time.monotonic()-start));save()
            print(j['name'],r['strict'],'/64',g,flush=True)
            if not g['passed']:
                state.update(status='gate_failed',reason=j['name']);break
        else: state['status']='validation_passed_manual_review'
    except KeyboardInterrupt:
        state['status']='interrupted'; raise
    except BaseException as exc:
        state.update(status='error',error=repr(exc)); raise
    finally:
        save()
        archive=out/'G1_step82_review.zip'; tmp=out/'review.tmp'
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'):
                    z.write(f,f.relative_to(out))
        os.replace(tmp,archive)
        print('STATUS:',state['status'],'\nREVIEW:',archive,flush=True)

if __name__=='__main__': main()
