#!/usr/bin/env python3
"""Step 90: 8192-step forward-error reward ablation for pure SAC with directional retention gates.
One unattended campaign; hash-pinned source generation, raw evaluation audits,
conditional regressions, compact review archive. No automatic promotion.
"""
import argparse
import csv
import statistics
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
REFERENCE_REL = 'runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
REFERENCE_SHA = '42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
PARENT_REL = 'runs/pure_sac/wind/20261204_082853_164960/sac_8192.pt'
PARENT_SHA = '70c3d1516ed54b1768b0639bee7315495d3ab8bddf6e29d0c71aea20addbaa34'
OLD_PARENT_REL = 'runs/pure_sac/wind/20261203_142615_574867/sac_4096.pt'
OLD_PARENT_SHA = '120a51bc749b0fc5c0ae481ed69a43c60fa07ce2bbb985c069814bc75461f840'
VERSIONS = dict(numpy='2.3.1',numba='0.64.0',torch='2.11.0+cu128',newton='1.5.2',scipy='1.17.0')
STEPS=8192
PLAN = dict(training_seed=91, training_steps=STEPS, num_envs=64, transitions=STEPS*64,
            command_center_probability=.75, command_range=[.15,.80], anchor=PARENT_SHA, reference=REFERENCE_SHA, longitudinal_branch=.60, tailwind_given_branch=.35,
            development_seeds_reused_from_step89=True, no_pi_seeds=[210,211], no_pi_winds=[32,36], high_wind_seeds=[210,211],
            high_winds=[40,43], low_wind_seed=320, low_winds=[0,10],
            forward_error_weight=8.0, head_error_improvement_min_m=.15, promotion='None; manual review and independent holdout required')

def require(test,msg):
    if not test: raise RuntimeError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def replace(s,old,new):
    require(s.count(old)==1,'Unexpected source anchor: '+old)
    return s.replace(old,new,1)

def build_trainer(s):
    for old,new in [
        ('Step 81: fixed-budget longitudinal SAC adaptation from SAC4096', 'Step 90: fixed-budget directional SAC adaptation from Step 87 SAC8192'),
        ("default=4096,choices=(4096,)","default=8192,choices=(8192,)"),
        ('def phase_index(k):return 0 if k<2048 else 1 if k<4096 else 2','def phase_index(k):return 0 if k<4096 else 1 if k<8192 else 2'),
        (OLD_PARENT_REL,PARENT_REL),(OLD_PARENT_SHA,PARENT_SHA),
        ('longitudinal=(rand()<.80)','longitudinal=(rand()<.60)'),
        ('long_heading=torch.where(rand()<.65,','long_heading=torch.where(rand()<.35,'),
        ('longitudinal_heading_fraction=.80, tailwind_fraction_of_longitudinal=.65','longitudinal_heading_fraction=.60, tailwind_fraction_of_longitudinal=.35'),
        ('# 80% near longitudinal directions, 65% of that branch tailwind, remainder','# 60% near longitudinal directions, 35% of that branch tailwind, remainder'),
        ("'--command_center_probability','.25'","'--command_center_probability','.75'"),
        ('and ta.randomize_forward_command and not ta.video','and math.isclose(ta.command_center_probability,.75) and ta.randomize_forward_command and not ta.video'),
        ('frozen initial SAC4096 actor','frozen initial Step 87 SAC8192 actor'),
        ('Step 81 4096-step retention-regularized SAC; warm-start SAC4096; expanded command conditioning and longitudinal-tailwind biased disturbance distribution; original reward','Step 90 8192-step retention-regularized SAC; warm-start Step 87 SAC8192; nominal command probability .75; headwind-biased longitudinal branch and increased uniform headings; original reward'),
    ]: s=replace(s,old,new)
    s=replace(s,"'--forward_error_weight','4'","'--forward_error_weight','8'")
    s=replace(s,'and ta.randomize_forward_command and not ta.video','and math.isclose(ta.forward_error_weight,8.) and ta.randomize_forward_command and not ta.video')
    s=replace(s,'original reward; no physical validation','forward error weight 8 (previously 4); no physical validation')
    compile(s,'<step90_training_worker>','exec')
    return s

def load_worker(path):
    name='_step90_'+path.stem
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m

def audit_function(m,limit):
    s=inspect.getsource(m.audit_screen)
    if limit==.35:
        s=replace(s,'max_correction=.25,','max_correction=.35,')
        s=replace(s,'<=.250001','<=.350001')
    ns=dict(vars(m));exec(compile(s,'<step90_raw_audit>','exec'),ns)
    return ns['audit_screen']

def compare(b,c):
    matched=b['initial_hash']==c['initial_hash'] and b['wind_hash']==c['wind_hash']
    return dict(matched=matched, strict_change=c['strict']-b['strict'],long_change=c['long']-b['long'],cross_change=c['cross']-b['cross'],fall_change=c['falls']-b['falls'],crossing_change=c['crossing']-b['crossing'],long_rmse_change=c['long_rmse']-b['long_rmse'])

def pair_metrics(out,b,c):
    def read(r):
        with (out/r['label']/'result_rollouts.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        def key(x):return tuple(x[k] for k in ('env_id','wind_reference_mps','heading_deg','gust_fraction','replica'))
        result={key(x):x for x in rows}
        require(len(rows)==len(result)==64,'Unexpected rollout count or duplicates')
        return result
    a,z=read(b),read(c);require(a.keys()==z.keys(),'Rollout key mismatch')
    require(b['initial_hash']==c['initial_hash'] and b['wind_hash']==c['wind_hash'],'Unmatched comparison')
    pairs=[(a[k],z[k]) for k in a]
    head=[(x,y) for x,y in pairs if float(x['heading_deg'])==180.]
    tail=[(x,y) for x,y in pairs if float(x['heading_deg'])==0.]
    cross=[(x,y) for x,y in pairs if float(x['heading_deg']) in (90.,270.)]
    require(len(head)==len(tail)==16 and len(cross)==32,'Unexpected direction allocation')
    return dict(new_falls=sum(int(y['fall'])>int(x['fall']) for x,y in pairs),
                cross_new_failures=sum(int(x['strict_success'])>int(y['strict_success']) for x,y in cross),
                head_abs_error_change=statistics.mean(abs(float(y['net_forward_m'])-10.)-abs(float(x['net_forward_m'])-10.) for x,y in head),
                tail_strict_change=sum(int(y['strict_success'])-int(x['strict_success']) for x,y in tail))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();require(not sys.flags.optimize,'Assertions must remain enabled')
    if a.dry_run: print(json.dumps(PLAN,indent=2));return
    root=a.root.resolve(); scripts=a.scripts.resolve();parent=root/PARENT_REL
    out=(a.output or root/'Shielding eval'/('Step90_reward_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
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
        require(sha(parent)==PARENT_SHA,'Step 87 parent checkpoint mismatch')
        reference=root/REFERENCE_REL
        require(sha(reference)==REFERENCE_SHA,'Step 81 reference checkpoint mismatch')
        for name,h in [(TRAIN_SOURCE,TRAIN_SHA),(EVAL_SOURCE,EVAL_SHA),(LOW_SOURCE,LOW_SHA)]:
            require(sha(scripts/name)==h,'Source mismatch: '+name)
            shutil.copy2(scripts/name,out/name)
        worker=out/'g1_step90_train_worker.py';worker.write_text(build_trainer((out/TRAIN_SOURCE).read_text()))
        state['worker_sha']=sha(worker);save()
        ew=out/EVAL_SOURCE; lw=out/LOW_SOURCE
        em=load_worker(ew); lm=load_worker(lw)
        ea=audit_function(em,.35);la=audit_function(lm,.25)
        for m in (em,lm):
            m.GAINS['walk']=(.75,.375);m.GAINS['retention']=(.25,.125)
            m.POLICIES['parent']=(str(parent),PARENT_SHA)
        trainpath=out/'training.json'
        traincmd=[sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--output',str(trainpath),'--seed','91','--steps',str(STEPS),'--num-envs','64','--batch-limit','32','--minutes','120']
        launch(traincmd+['--preflight'],out/'preflight.log')
        shutil.copy2(root/'train_sac.py',out/'trainer_source_snapshot.py')
        def evaluate(label,m,audit,source,source_sha,ckpt,ckpt_sha,gain,seed,lo,hi,mode,batch):
            folder=out/label;folder.mkdir();path=folder/'result.json';kp,ki=m.GAINS[gain]
            policy='parent' if ckpt_sha==PARENT_SHA else 'reference' if ckpt_sha==REFERENCE_SHA else 'candidate';m.POLICIES[policy]=(str(ckpt),ckpt_sha)
            cmd=[sys.executable,str(source),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',ckpt_sha,'--seed',str(seed),'--num-envs','64','--steps','1000','--wind-speeds',str(lo),str(hi),'--wind-mode',mode,'--longitudinal-scale','1.0','--controller','no_pi' if gain=='off' else 'cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--wake-hz','500','--batch-limit',str(batch),'--output',str(path)]
            state['active_job']=label;save();start=time.monotonic()
            launch(cmd,folder/'run.log')
            r=audit(path,m.Job(policy,gain,seed,lo,hi,mode,1.),source_sha,require_video=False)
            d=json.loads(path.read_text());require(d['settings']['batch_limit']==batch,'Unexpected batch limit')
            r.update(label=label,wall_seconds=time.monotonic()-start)
            state['records'].append(r);save();print('DONE',label,r['strict'],'/64 falls',r['falls'],flush=True)
            return r
        # Establish the first matched baseline before spending the training budget.
        b=evaluate('parent_no_pi_210',em,ea,ew,EVAL_SHA,parent,PARENT_SHA,'off',210,32,36,'ou',32)
        state['active_job']='training';save();launch(traincmd,out/'training.log')
        d=json.loads(trainpath.read_text());ta=d['training_args']
        require(d['adaptation_run_pass'] and d['source_unchanged'] and d['completed_steps']==STEPS and d['wrapper_sha256']==sha(worker),'Training audit failed')
        require(ta['retention_reference_sha256']==PARENT_SHA and ta['command_center_probability']==.75 and ta['command_min_mps']==.15 and ta['command_max_mps']==.8 and ta['forward_error_weight']==8.0 and not ta['video'],'Unexpected training settings')
        require(ta['robust_gust_training']['longitudinal_heading_fraction']==.60 and ta['robust_gust_training']['tailwind_fraction_of_longitudinal']==.35 and not ta['robust_gust_training']['train_pi'],'Unexpected wind training distribution')
        ckpt=Path(d['final_checkpoint']);ckpt_sha=d['final_checkpoint_sha256']
        require(ckpt.resolve()!=parent.resolve() and sha(ckpt)==ckpt_sha,'Candidate checkpoint hash or path mismatch')
        state['candidate']=str(ckpt);state['candidate_sha']=ckpt_sha
        for name in ('train_metrics.csv','run_config.json'):shutil.copy2(ckpt.parent/name,out/name)
        require(sha(out/'train_metrics.csv')==d['metrics_csv_sha256'],'Training metrics mismatch');save()
        c=evaluate('candidate_no_pi_210',em,ea,ew,EVAL_SHA,ckpt,ckpt_sha,'off',210,32,36,'ou',32)
        x=compare(b,c);x.update(pair_metrics(out,b,c))
        state['comparisons'].append(dict(seed=210,kind='no_pi',**x));save()
        def screen(x):
            return x['matched'] and x['cross_change']>=0 and x['fall_change']<=0 and x['crossing_change']<=0 and x['new_falls']==0
        if not screen(x):state.update(status='no_pi_safety_failed');return
        b2=evaluate('parent_no_pi_211',em,ea,ew,EVAL_SHA,parent,PARENT_SHA,'off',211,32,36,'ou',32)
        c2=evaluate('candidate_no_pi_211',em,ea,ew,EVAL_SHA,ckpt,ckpt_sha,'off',211,32,36,'ou',32)
        y=compare(b2,c2);y.update(pair_metrics(out,b2,c2))
        state['comparisons'].append(dict(seed=211,kind='no_pi',**y));save()
        if not (screen(y) and (x['head_abs_error_change']+y['head_abs_error_change'])/2<=-.15
                and x['tail_strict_change']+y['tail_strict_change']>=0
                and x['long_change']+y['long_change']>=0
                and x['long_rmse_change']+y['long_rmse_change']<0):
            state.update(status='directional_screen_failed');return
        lo=evaluate('candidate_low_wind',lm,la,lw,LOW_SHA,ckpt,ckpt_sha,'retention',320,0,10,'sinusoid',64)
        if not (lo['strict']==64 and lo['full_gate'] and lo['falls']==0 and lo['crossing']==0 and lo['survived']==64 and lo['rmse']<=.1278):
            state.update(status='retention_failed');return
        high=[]
        for seed in (210,211):
            b3=evaluate(f'reference_cascade_{seed}',em,ea,ew,EVAL_SHA,reference,REFERENCE_SHA,'walk',seed,40,43,'ou',32)
            c3=evaluate(f'candidate_cascade_{seed}',em,ea,ew,EVAL_SHA,ckpt,ckpt_sha,'walk',seed,40,43,'ou',32)
            q=compare(b3,c3);q.update(pair_metrics(out,b3,c3))
            state['comparisons'].append(dict(seed=seed,kind='cascade_vs_step81',**q));save()
            high.append(q)
        if not all(screen(q) and q['strict_change']>=0 and q['cross_new_failures']==0 for q in high):
            state.update(status='high_wind_regression');return
        state.update(status='candidate_for_manual_review')
    except KeyboardInterrupt:
        state.update(status='interrupted');raise
    except BaseException as exc:
        state.update(status='error',error=repr(exc));raise
    finally:
        save();archive=out/'G1_step90_review.zip';temp=out/'review.tmp'
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'):z.write(f,f.relative_to(out))
        os.replace(temp,archive);print('STATUS:',state['status'],'\nREVIEW:',archive,flush=True)

if __name__=='__main__':main()
