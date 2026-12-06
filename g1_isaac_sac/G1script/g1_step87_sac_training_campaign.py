#!/usr/bin/env python3
"""Step 87: 8192-step pure SAC adaptation for reduced longitudinal PI dependence.
One unattended campaign; hash-pinned source generation, raw evaluation audits,
conditional regressions, compact review archive. No automatic promotion.
"""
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

TRAIN_SOURCE = 'g1_step81_longitudinal_sac_v2.py'
TRAIN_SHA = '585929d23e226c7e3eb9c551379791980a5b6d0719b6eddb775369bb0e48852a'
EVAL_SOURCE = 'g1_step79_pi_authority.py'
EVAL_SHA = '159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49'
LOW_SOURCE = 'g1_overnight_74_3.py'
LOW_SHA = 'cdd59f26aeb31a174ff23ab586d764071eeb3f5d459923b1477b5fb5eae70fbb'
PARENT_REL = 'runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
PARENT_SHA = '42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
OLD_PARENT_REL = 'runs/pure_sac/wind/20261203_142615_574867/sac_4096.pt'
OLD_PARENT_SHA = '120a51bc749b0fc5c0ae481ed69a43c60fa07ce2bbb985c069814bc75461f840'
VERSIONS = dict(numpy='2.3.1',numba='0.64.0',torch='2.11.0+cu128',newton='1.5.2',scipy='1.17.0')
STEPS=8192
PLAN = dict(training_seed=89, training_steps=STEPS, num_envs=64, transitions=STEPS*64,
            command_center_probability=.75, command_range=[.15,.80], anchor=PARENT_SHA,
            no_pi_seeds=[206,207], no_pi_winds=[32,36], high_wind_seed=206,
            high_winds=[40,43], low_wind_seed=320, low_winds=[0,10],
            promotion='None; manual review and independent holdout required')

def require(test,msg):
    if not test: raise RuntimeError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def replace(s,old,new):
    require(s.count(old)==1,'Unexpected source anchor: '+old)
    return s.replace(old,new,1)

def build_trainer(s):
    for old,new in [
        ('Step 81: fixed-budget longitudinal SAC adaptation from SAC4096', 'Step 87: fixed-budget longitudinal SAC adaptation from Step 81 SAC4096'),
        ("default=4096,choices=(4096,)","default=8192,choices=(8192,)"),
        ('def phase_index(k):return 0 if k<2048 else 1 if k<4096 else 2','def phase_index(k):return 0 if k<4096 else 1 if k<8192 else 2'),
        (OLD_PARENT_REL,PARENT_REL),(OLD_PARENT_SHA,PARENT_SHA),
        ("'--command_center_probability','.25'","'--command_center_probability','.75'"),
        ('and ta.randomize_forward_command and not ta.video','and math.isclose(ta.command_center_probability,.75) and ta.randomize_forward_command and not ta.video'),
        ('frozen initial SAC4096 actor','frozen initial Step 81 SAC4096 actor'),
        ('Step 81 4096-step retention-regularized SAC; warm-start SAC4096; expanded command conditioning and longitudinal-tailwind biased disturbance distribution; original reward','Step 87 8192-step retention-regularized SAC; warm-start Step 81 SAC4096; nominal command probability .75; existing longitudinal-tailwind biased disturbance distribution; original reward'),
    ]: s=replace(s,old,new)
    compile(s,'<step87_training_worker>','exec')
    return s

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
    out=(a.output or root/'Shielding eval'/('Step87_SAC_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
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
        for name,h in [(TRAIN_SOURCE,TRAIN_SHA),(EVAL_SOURCE,EVAL_SHA),(LOW_SOURCE,LOW_SHA)]:
            require(sha(scripts/name)==h,'Source mismatch: '+name)
            shutil.copy2(scripts/name,out/name)
        worker=out/'g1_step87_train_worker.py';worker.write_text(build_trainer((out/TRAIN_SOURCE).read_text()))
        state['worker_sha']=sha(worker);save()
        ew=out/EVAL_SOURCE; lw=out/LOW_SOURCE
        em=load_worker(ew); lm=load_worker(lw)
        ea=audit_function(em,.35);la=audit_function(lm,.25)
        for m in (em,lm):
            m.GAINS['walk']=(.75,.375);m.GAINS['retention']=(.25,.125)
            m.POLICIES['parent']=(str(parent),PARENT_SHA)
        trainpath=out/'training.json'
        traincmd=[sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--output',str(trainpath),'--seed','89','--steps',str(STEPS),'--num-envs','64','--batch-limit','32','--minutes','120']
        launch(traincmd+['--preflight'],out/'preflight.log')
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
        # Establish the first matched baseline before spending the training budget.
        b=evaluate('parent_no_pi_206',em,ea,ew,EVAL_SHA,parent,PARENT_SHA,'off',206,32,36,'ou',32)
        state['active_job']='training';save();launch(traincmd,out/'training.log')
        d=json.loads(trainpath.read_text());ta=d['training_args']
        require(d['adaptation_run_pass'] and d['source_unchanged'] and d['completed_steps']==STEPS and d['wrapper_sha256']==sha(worker),'Training audit failed')
        require(ta['retention_reference_sha256']==PARENT_SHA and ta['command_center_probability']==.75 and ta['command_min_mps']==.15 and ta['command_max_mps']==.8 and not ta['video'],'Unexpected training settings')
        ckpt=Path(d['final_checkpoint']);ckpt_sha=d['final_checkpoint_sha256']
        require(ckpt.resolve()!=parent.resolve() and sha(ckpt)==ckpt_sha,'Candidate checkpoint hash or path mismatch')
        state['candidate']=str(ckpt);state['candidate_sha']=ckpt_sha
        for name in ('train_metrics.csv','run_config.json'):shutil.copy2(ckpt.parent/name,out/name)
        require(sha(out/'train_metrics.csv')==d['metrics_csv_sha256'],'Training metrics mismatch');save()
        c=evaluate('candidate_no_pi_206',em,ea,ew,EVAL_SHA,ckpt,ckpt_sha,'off',206,32,36,'ou',32)
        x=compare(b,c);state['comparisons'].append(dict(seed=206,kind='no_pi',**x));save()
        # A screening heuristic, not a significance claim. Fail closed on unmatched trials.
        def screen(x):return x['matched'] and x['long_change']>0 and x['cross_change']>=0 and x['fall_change']<=0 and x['crossing_change']<=0
        if not screen(x):state.update(status='no_pi_screen_failed');return
        b2=evaluate('parent_no_pi_207',em,ea,ew,EVAL_SHA,parent,PARENT_SHA,'off',207,32,36,'ou',32)
        c2=evaluate('candidate_no_pi_207',em,ea,ew,EVAL_SHA,ckpt,ckpt_sha,'off',207,32,36,'ou',32)
        y=compare(b2,c2);state['comparisons'].append(dict(seed=207,kind='no_pi',**y));save()
        if not screen(y) or x['long_change']+y['long_change']<4:state.update(status='no_pi_replication_failed');return
        lo=evaluate('candidate_low_wind',lm,la,lw,LOW_SHA,ckpt,ckpt_sha,'retention',320,0,10,'sinusoid',64)
        if not (lo['strict']==64 and lo['full_gate'] and lo['falls']==0 and lo['crossing']==0 and lo['survived']==64 and lo['rmse']<=.1278):state.update(status='retention_failed');return
        b3=evaluate('parent_cascade_206',em,ea,ew,EVAL_SHA,parent,PARENT_SHA,'walk',206,40,43,'ou',32)
        c3=evaluate('candidate_cascade_206',em,ea,ew,EVAL_SHA,ckpt,ckpt_sha,'walk',206,40,43,'ou',32)
        z=compare(b3,c3);state['comparisons'].append(dict(seed=206,kind='cascade',**z))
        if not (z['matched'] and z['strict_change']>=0 and z['cross_change']>=0 and z['fall_change']<=0 and z['crossing_change']<=0):state.update(status='high_wind_regression');return
        state.update(status='candidate_for_manual_review')
    except KeyboardInterrupt:
        state.update(status='interrupted');raise
    except BaseException as exc:
        state.update(status='error',error=repr(exc));raise
    finally:
        save();archive=out/'G1_step87_review.zip';temp=out/'review.tmp'
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'):z.write(f,f.relative_to(out))
        os.replace(temp,archive);print('STATUS:',state['status'],'\nREVIEW:',archive,flush=True)

if __name__=='__main__':main()
