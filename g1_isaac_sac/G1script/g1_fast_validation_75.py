#!/usr/bin/env python3
"""Step 75D/E: conditional frozen-policy validation using the unchanged 74.3 worker.
No training or automatic checkpoint promotion. Resume by repeating the command.
"""
import argparse, csv, fcntl, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, time, zipfile
from pathlib import Path

SOURCE_SHA='cdd59f26aeb31a174ff23ab586d764071eeb3f5d459923b1477b5fb5eae70fbb'
CANDIDATE=('runs/pure_sac/wind/20261203_124606_952961/sac_2048.pt','a07eb0927aab8128077905f81f7cda1698a81c38dc6cb38aff233f46b1fe63b3')

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load_worker(p):
    if digest(p)!=SOURCE_SHA: raise RuntimeError('Evaluator SHA-256 mismatch; do not substitute another version.')
    spec=importlib.util.spec_from_file_location('g1_worker_75',p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.POLICIES['ret2048']=CANDIDATE
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();assert not sys.flags.optimize, 'Audit assertions must be enabled'
    a.root=a.root.resolve();a.scripts=a.scripts.resolve()
    worker=a.scripts/'g1_overnight_74_3.py';m=load_worker(worker)
    jobs=[m.Job('ret2048','full',90,30,36,'sinusoid',1.35),m.Job('ret2048','full',95,30,36,'ou',1.35),m.Job('ret2048','full',96,30,36,'sinusoid',1.35),m.Job('inc4254','full',401,0,20,'sinusoid',1.),m.Job('ret2048','full',401,0,20,'sinusoid',1.)]
    if a.dry_run:
        print('\n'.join(j.key for j in jobs));print('Stop on first high-load eligibility failure; low-wind pair conditional.');return
    out=(a.output or a.root/'Shielding eval'/'Fast_validation_75_v1').resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    report={'status':'running','worker_sha256':SOURCE_SHA,'runner_sha256':digest(Path(__file__)),'records':[],'promotion':'None; manual review required.'}
    paths=[]
    def save():
        m.atomic_json(out/'summary.json',report)
    def audit(j,path,video):
        r=m.audit_screen(path,j,SOURCE_SHA,video);r['path']=str(path);return r
    def run(j,video):
        # A completed manual 75D screen is reusable only after the exact audit.
        existing=a.root/'Shielding eval'/'Locomotion_75D'/'retention2048_full_seed90.json'
        if j==jobs[0] and existing.is_file() and existing.with_suffix('.npz').is_file() and all(existing.with_name(existing.stem+s).is_file() for s in ('_rollouts.csv','_conditions.csv')):
            path=existing;r=audit(j,path,True);r['reused']=True
        else:
            folder=out/j.key;folder.mkdir(exist_ok=True)
            if (folder/'complete.json').is_file():
                path=Path(json.loads((folder/'complete.json').read_text())['path']);r=audit(j,path,video);r['reused']=True
            else:
                if shutil.disk_usage(out).free<3*2**30: raise RuntimeError('Less than 3 GiB free disk space.')
                n=1
                while (folder/f'attempt_{n:03d}').exists():n+=1
                attempt=folder/f'attempt_{n:03d}';attempt.mkdir();path=attempt/'result.json'
                rel,sha=m.POLICIES[j.policy];ckpt=a.root/rel
                if digest(ckpt)!=sha: raise RuntimeError('Checkpoint hash mismatch: '+str(ckpt))
                kp,ki=m.GAINS[j.gain]
                cmd=[sys.executable,str(worker),'--worker','--root',str(a.root),'--scripts',str(a.scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',sha,'--seed',str(j.seed),'--wind-speeds',str(j.low),str(j.high),'--wind-mode',j.mode,'--longitudinal-scale',str(j.scale),'--controller','cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--output',str(path)]
                if video:cmd+=['--video']
                print('RUN',j.key,'log:',attempt/'run.log',flush=True);t=time.monotonic()
                report['active']=j.key;save()
                with (attempt/'run.log').open('w') as f:
                    proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    try:rc=proc.wait()
                    except KeyboardInterrupt:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        raise
                if rc:raise RuntimeError(f'Worker exit {rc}; see {attempt}/run.log')
                r=audit(j,path,video);r.update(reused=False,wall_seconds=time.monotonic()-t)
                m.atomic_json(folder/'complete.json',{'path':str(path)})
        paths.append((j.key,path));report['records'].append(r);report['active']=None;save()
        print(f'{j.key}: strict {r["strict"]}/64; falls {r["falls"]}; crossing {r["crossing"]}; RMSE {r["rmse"]:.4f}',flush=True)
        return r
    def compare_archived(j,r):
        # The previous overnight incumbent screen is an exact settings match.
        base=m.Job('inc4254',j.gain,j.seed,j.low,j.high,j.mode,j.scale)
        archive=a.root/'Shielding eval'/'Overnight_74_3_v1'/'screens'/base.key
        for path in sorted(archive.glob('attempt_*/result.json')):
            if not path.with_suffix('.npz').is_file():continue
            d=json.loads(path.read_text());b=audit(base,path,d['video_requested'])
            assert b['initial_hash']==r['initial_hash'] and b['wind_hash']==r['wind_hash'], 'Matched comparison hash mismatch'
            r['matched_incumbent']={k:b[k] for k in ('strict','long','cross','falls','crossing','rmse','long_rmse','json_sha','npz_sha','path','initial_hash','wind_hash')};paths.append((base.key,path));save();return
        r['matched_incumbent']='Raw archived screen unavailable; comparison not independently verified.';save()
    try:
        save()
        for i,j in enumerate(jobs[:3]):
            r=run(j,i==0);compare_archived(j,r)
            if not m.eligible(r):
                report.update(status='high_load_gate_failed',reason=j.key);break
        else:
            b=run(jobs[3],False);r=run(jobs[4],True)
            assert b['initial_hash']==r['initial_hash'] and b['wind_hash']==r['wind_hash'],'Fresh regression matching failed'
            passed=bool(b['full_gate'] and m.safety(b) and r['full_gate'] and m.safety(r) and r['rmse']<=1.10*b['rmse'])
            report.update(status='candidate_for_review' if passed else 'regression_gate_failed',regression_rmse_limit=1.10*b['rmse'],regression_pass=passed)
    except KeyboardInterrupt:report.update(status='interrupted');print('Interrupted; completed results retained.',flush=True)
    except Exception as e:report.update(status='error',error=repr(e));raise
    finally:
        save();archive=out/'G1_fast_validation_75_review.zip';tmp=archive.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(out/'summary.json','summary.json');z.write(Path(__file__),'source/'+Path(__file__).name);z.write(worker,'source/'+worker.name)
            for key,path in paths:
                for f in (path,path.with_name(path.stem+'_rollouts.csv'),path.with_name(path.stem+'_conditions.csv'),path.parent/'run.log',path.parent/'runtime_configuration.json'):
                    if f.is_file():z.write(f,key+'/'+f.name)
            # Include logs from incomplete attempts too, avoiding collisions with results.
            for f in out.glob('*/attempt_*/run.log'):z.write(f,'logs/'+str(f.relative_to(out)))
        os.replace(tmp,archive);lock.close();print('Review archive:',archive,flush=True);print('Status:',report['status'],flush=True)

if __name__=='__main__':main()
