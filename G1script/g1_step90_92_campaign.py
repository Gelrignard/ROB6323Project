#!/usr/bin/env python3
"""Steps 90–92: independent reward, alpha-floor and temporal-history SAC branches.
Sequential GPU jobs, shared matched baseline, isolated workers and review ZIP.
Never modifies original project source or promotes a checkpoint.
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


BRANCHES = {
    90: dict(reward=8., alpha_floor=None, lags=[0,1,2,3]),
    91: dict(reward=4., alpha_floor=.001, lags=[0,1,2,3]),
    92: dict(reward=4., alpha_floor=None, lags=[0,1,3,6]),
}
# The same code is embedded into the temporal training and evaluation workers.
# The original buffer handles terminal observations and reset masking.
TEMPORAL_CODE = r"""
def make_temporal_history(Base):
    import torch
    lags = (0, 1, 3, 6)
    def probe(n):
        initial = torch.zeros((2,84))
        h = Base(initial, n)
        done = torch.zeros(2, dtype=torch.bool)
        for t in range(1,8):
            _, x = h.advance(torch.full_like(initial,float(t)),done,None)
            assert torch.equal(x,h.flattened())
        return h.flattened()[0].reshape(n,84)[:,0].tolist()
    four, seven = probe(4), probe(7)
    if four == [7.,6.,5.,4.] and seven == [7.,6.,5.,4.,3.,2.,1.]:
        indices = lags
    elif four == [4.,5.,6.,7.] and seven == [1.,2.,3.,4.,5.,6.,7.]:
        indices = tuple(6-l for l in reversed(lags))
    else:
        raise RuntimeError(f'Unsupported original history order: {four}, {seven}')
    class TemporalHistory:
        def __init__(self, initial, history_len):
            if history_len != 4 or initial.shape[-1] != 84:
                raise RuntimeError('Temporal history requires 84 observations and 4 output frames')
            self.buffer = Base(initial,7)
        def select(self,x):
            if x.ndim != 2 or x.shape[-1] != 588:
                raise RuntimeError('Unexpected seven-frame history shape')
            return x.reshape(-1,7,84)[:,indices,:].reshape(-1,336).contiguous()
        def flattened(self):
            return self.select(self.buffer.flattened())
        def advance(self,next_obs,done,final_obs):
            terminal,new = self.buffer.advance(next_obs,done,final_obs)
            return self.select(terminal),self.select(new)
    # Exercise chronology, selective reset, terminal observation and output shape.
    h = TemporalHistory(torch.zeros((2,84)),4)
    off = torch.zeros(2,dtype=torch.bool)
    for t in range(1,8):
        h.advance(torch.full((2,84),float(t)),off,None)
    expected = [7.,6.,4.,1.] if indices == lags else [1.,4.,6.,7.]
    assert h.flattened()[0].reshape(4,84)[:,0].tolist()==expected
    done=torch.tensor([True,False]); nxt=torch.stack([torch.full((84,),99.),torch.full((84,),8.)]); final=torch.full((2,84),8.)
    terminal,new=h.advance(nxt,done,final)
    assert terminal.shape==new.shape==(2,336)
    assert torch.all(new[0]==99.)
    expected_terminal=[8.,7.,5.,2.] if indices==lags else [2.,5.,7.,8.]
    assert terminal[0].reshape(4,84)[:,0].tolist()==expected_terminal
    assert new[1].reshape(4,84)[:,0].tolist()==expected_terminal
    assert torch.equal(h.flattened(),new)
    return TemporalHistory
"""

def with_temporal_code(s):
    # Insert after imports and before main/worker definitions; no dependency on a sidecar module.
    marker='\ndef load_module('
    require(s.count(marker)==1,'Unexpected load_module anchor')
    return s.replace(marker,'\n'+TEMPORAL_CODE+'\n'+marker,1)

def build_branch(s,number):
    b=BRANCHES[number];s=build_trainer(s)
    if number != 90:
        s=s.replace('Step 90:',f'Step {number}:').replace('Step 90 8192-step',f'Step {number} 8192-step')
    if number != 90:
        s=replace(s,"'--forward_error_weight','8'","'--forward_error_weight','4'")
        s=replace(s,'math.isclose(ta.forward_error_weight,8.)','math.isclose(ta.forward_error_weight,4.)')
        s=replace(s,'forward error weight 8 (previously 4)',f'forward error weight 4; Step {number} isolated intervention')
    s=replace(s,'ta.retention_weight=1.0',f'ta.retention_weight=1.0\n    ta.research_step={number}\n    ta.temporal_observation_lags={b["lags"]!r}\n    ta.exploration_alpha_floor={b["alpha_floor"]!r}')
    if number==91:
        # Apply to the actual entropy parameter before and after every optimizer update.
        s=replace(s,'        metrics=retention_update(agent,batch)', '''        floor = math.log(ta.exploration_alpha_floor)
        with torch.no_grad():
            agent.log_alpha.clamp_(min=floor)
        metrics=retention_update(agent,batch)
        with torch.no_grad():
            agent.log_alpha.clamp_(min=floor)
        metrics['alpha']=float(agent.log_alpha.detach().exp().item())
        if metrics['alpha'] < ta.exploration_alpha_floor * (1-1e-6):
            raise RuntimeError('Alpha floor violation')
        update_audit['alpha_floor_min_observed']=min(update_audit.get('alpha_floor_min_observed',float('inf')),metrics['alpha'])''')
    if number==92:
        s=with_temporal_code(s)
        s=replace(s,"    train=load_module('_verified_sac_trainer',root/'train_sac.py')", """    train=load_module('_verified_sac_trainer',root/'train_sac.py')
    import g1_wind_sac_14.history as history_module
    original_history=history_module.ObservationHistory
    temporal_history=make_temporal_history(original_history)
    history_module.ObservationHistory=temporal_history
    if hasattr(train,'ObservationHistory'):
        if train.ObservationHistory is not original_history:
            raise RuntimeError('Unexpected trainer history binding')
        train.ObservationHistory=temporal_history""")
        # Count actual calls, ensuring the trainer really used the changed observations.
        s=replace(s,'    history_module.ObservationHistory=temporal_history','''    temporal_counts={'init':0,'advance':0}
    class CountedHistory(temporal_history):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);temporal_counts['init']+=1
        def advance(self,*args,**kwargs):
            result=super().advance(*args,**kwargs);temporal_counts['advance']+=1;return result
    temporal_history=CountedHistory
    history_module.ObservationHistory=temporal_history''')
        s=replace(s,"        result['update_audit']=update_audit","        result['update_audit']=update_audit\n        result['temporal_history_counts']=temporal_counts")
        s=replace(s,"        result['adaptation_run_pass']=bool(","        result['adaptation_run_pass']=bool(temporal_counts['init']>0 and temporal_counts['advance']==completed and ")
    compile(s,f'<step{number}_worker>','exec');return s

def build_temporal_eval(s):
    s=with_temporal_code(s)
    s=replace(s,'    validate_checkpoint_contract(saved)','''    validate_checkpoint_contract(saved)
    if saved['training_args'].get('temporal_observation_lags') != [0,1,3,6]:
        raise RuntimeError('Checkpoint not marked for temporal observations')
    ObservationHistory=make_temporal_history(ObservationHistory)''')
    compile(s,'<temporal_evaluator>','exec');return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();require(not sys.flags.optimize,'Assertions must remain enabled')
    plan=dict(branches=BRANCHES, common=dict(parent=PARENT_SHA,reference=REFERENCE_SHA,training_seed=91,steps=STEPS,envs=64,training_pi=False,development_seeds=[210,211],no_pi_winds=[32,36],high_winds=[40,43],low_winds=[0,10],low_seed=320), total_training_transitions=3*STEPS*64, promotion='None')
    if a.dry_run: print(json.dumps(plan,indent=2));return
    root=a.root.resolve();scripts=a.scripts.resolve();parent=root/PARENT_REL;reference=root/REFERENCE_REL
    out=(a.output or root/'Shielding eval'/('Step90_92_'+time.strftime('%Y%m%d_%H%M%S'))).resolve();out.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',plan=plan,campaign_sha=sha(__file__),records=[],branches={},promotion='None')
    def save():
        tmp=out/'summary.tmp';tmp.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n');os.replace(tmp,out/'summary.json')
    def launch(cmd,log):
        require(shutil.disk_usage(out).free>=5*2**30,'Less than 5 GiB free disk space')
        print('RUN',log,flush=True)
        with log.open('x') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=proc.wait()
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
        require(rc==0,f'Worker exit {rc}; inspect {log}')
    try:
        save();shutil.copy2(__file__,out/Path(__file__).name)
        import torch
        versions={k:md.version(k) for k in VERSIONS};state['versions']=versions
        require(versions==VERSIONS and torch.cuda.is_available(),'Core dependency or CUDA mismatch')
        (out/'dependencies.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in md.distributions() if d.metadata['Name']))+'\n')
        require(sha(parent)==PARENT_SHA and sha(reference)==REFERENCE_SHA,'Checkpoint hash mismatch')
        for name,h in [(TRAIN_SOURCE,TRAIN_SHA),(EVAL_SOURCE,EVAL_SHA),(LOW_SOURCE,LOW_SHA)]:
            require(sha(scripts/name)==h,'Source mismatch: '+name);shutil.copy2(scripts/name,out/name)
        # Generate every worker and run every source preflight before expensive simulations.
        workers={};src=(out/TRAIN_SOURCE).read_text()
        for number in BRANCHES:
            folder=out/f'step{number}';folder.mkdir();worker=folder/f'g1_step{number}_train_worker.py';worker.write_text(build_branch(src,number));workers[number]=worker
        ew=out/EVAL_SOURCE;lw=out/LOW_SOURCE
        tew=out/'g1_step92_temporal_high_worker.py';tlw=out/'g1_step92_temporal_low_worker.py'
        tew.write_text(build_temporal_eval(ew.read_text()));tlw.write_text(build_temporal_eval(lw.read_text()))
        # Check actual history implementation against a terminal/reset test on CPU.
        sys.path.insert(0,str(root))
        require(sha(root/'g1_wind_sac_14/history.py')=='2f193218182ba50e00f577c938b54e1c78e24fe54fa7f18b2aa7463c9e42ed9f','History source changed')
        try:
            from g1_wind_sac_14.history import ObservationHistory
            ns={};exec(TEMPORAL_CODE,ns);ns['make_temporal_history'](ObservationHistory)
        except Exception as exc:
            # This is specific to the experimental temporal adapter; keep the
            # two standard-history branches available. Hash mismatches above
            # still abort the entire campaign.
            state['temporal_contract_preflight']='failed'
            state['temporal_contract_error']=repr(exc)
            print('Step 92 blocked by temporal preflight:',repr(exc),flush=True)
        else:state['temporal_contract_preflight']='passed'
        save()
        def traincmd(number):
            worker=workers[number]
            return [sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--output',str(worker.parent/'training.json'),'--seed','91','--steps',str(STEPS),'--num-envs','64','--batch-limit','32','--minutes','120']
        for number in BRANCHES:launch(traincmd(number)+['--preflight'],workers[number].parent/'preflight.log')
        shutil.copy2(root/'train_sac.py',out/'trainer_source_snapshot.py');shutil.copy2(root/'g1_wind_sac_14/history.py',out/'history_source_snapshot.py');shutil.copy2(root/'g1_wind_sac_14/sac.py',out/'sac_source_snapshot.py')
        evals={}
        for f,limit in ((ew,.35),(lw,.25),(tew,.35),(tlw,.25)):
            m=load_worker(f);m.GAINS['walk']=(.75,.375);m.GAINS['retention']=(.25,.125)
            evals[f]=(m,audit_function(m,limit),sha(f))
        def evaluate(label,source,ckpt,ckpt_sha,gain,seed,lo,hi,mode,batch):
            m,audit,source_sha=evals[source];folder=out/label;folder.mkdir(parents=True);path=folder/'result.json';kp,ki=m.GAINS[gain]
            policy='parent' if ckpt_sha==PARENT_SHA else 'reference' if ckpt_sha==REFERENCE_SHA else 'candidate';m.POLICIES[policy]=(str(ckpt),ckpt_sha)
            cmd=[sys.executable,str(source),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',ckpt_sha,'--seed',str(seed),'--num-envs','64','--steps','1000','--wind-speeds',str(lo),str(hi),'--wind-mode',mode,'--longitudinal-scale','1.0','--controller','no_pi' if gain=='off' else 'cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--wake-hz','500','--batch-limit',str(batch),'--output',str(path)]
            state['active_job']=label;save();start=time.monotonic();launch(cmd,folder/'run.log')
            r=audit(path,m.Job(policy,gain,seed,lo,hi,mode,1.),source_sha,require_video=False)
            d=json.loads(path.read_text());require(d['settings']['batch_limit']==batch,'Unexpected batch limit')
            r.update(label=label,wall_seconds=time.monotonic()-start,evaluator_sha=source_sha,checkpoint_sha=ckpt_sha)
            state['records'].append(r);save();print('DONE',label,r['strict'],'/64 falls',r['falls'],flush=True);return r
        def paired(b,c):
            x=compare(b,c);x.update(pair_metrics(out,b,c));return x
        def safety(x):return x['matched'] and x['cross_change']>=0 and x['fall_change']<=0 and x['crossing_change']<=0 and x['new_falls']==0 and x['cross_new_failures']==0
        bases={seed:evaluate(f'parent_no_pi_{seed}',ew,parent,PARENT_SHA,'off',seed,32,36,'ou',32) for seed in (210,211)}
        highbases={}
        for number,bconf in BRANCHES.items():
            worker=workers[number];folder=worker.parent
            if number==92 and state['temporal_contract_preflight']!='passed':
                state['branches'][str(number)]=dict(status='blocked_temporal_contract',worker_sha=sha(worker),comparisons=[]);save();continue
            branch=dict(status='training',worker_sha=sha(worker),comparisons=[]);state['branches'][str(number)]=branch;state['active_job']=f'step{number}_training';save()
            launch(traincmd(number),folder/'training.log');d=json.loads((folder/'training.json').read_text());ta=d['training_args']
            require(d['adaptation_run_pass'] and d['source_unchanged'] and d['completed_steps']==STEPS and d['wrapper_sha256']==sha(worker),'Training audit failed')
            require(ta['research_step']==number and ta['retention_reference_sha256']==PARENT_SHA and ta['command_center_probability']==.75 and ta['command_min_mps']==.15 and ta['command_max_mps']==.8 and ta['forward_error_weight']==bconf['reward'] and not ta['video'] and ta['temporal_observation_lags']==bconf['lags'] and ta['exploration_alpha_floor']==bconf['alpha_floor'],'Unexpected training settings')
            require(ta['robust_gust_training']['longitudinal_heading_fraction']==.60 and ta['robust_gust_training']['tailwind_fraction_of_longitudinal']==.35 and not ta['robust_gust_training']['train_pi'],'Unexpected wind training distribution')
            ckpt=Path(d['final_checkpoint']);ckpt_sha=d['final_checkpoint_sha256'];require(ckpt.resolve()!=parent.resolve() and sha(ckpt)==ckpt_sha,'Candidate checkpoint hash mismatch')
            saved=torch.load(ckpt,map_location='cpu',weights_only=True)
            require(saved['training_args']['temporal_observation_lags']==bconf['lags'] and saved['training_args']['research_step']==number and tuple(saved['dimensions'])==(336,14),'Checkpoint metadata mismatch')
            if number==91:require(d['update_audit']['alpha_floor_min_observed']>=.001*(1-1e-6) and float(saved['agent']['log_alpha'].exp().item())>=.001*(1-1e-6),'Alpha intervention missing')
            if number==92:require(d['temporal_history_counts']['advance']==STEPS,'Temporal observation intervention missing')
            del saved
            branch.update(candidate=str(ckpt),candidate_sha=ckpt_sha,training_json_sha=sha(folder/'training.json'))
            for name in ('train_metrics.csv','run_config.json'):shutil.copy2(ckpt.parent/name,folder/name)
            require(sha(folder/'train_metrics.csv')==d['metrics_csv_sha256'],'Training CSV mismatch');save()
            ehi,elo=(tew,tlw) if number==92 else (ew,lw)
            pairs=[]
            for seed in (210,211):
                c=evaluate(f'step{number}/candidate_no_pi_{seed}',ehi,ckpt,ckpt_sha,'off',seed,32,36,'ou',32)
                x=paired(bases[seed],c);pairs.append(x);branch['comparisons'].append(dict(seed=seed,kind='no_pi',**x));save()
            directional=all(safety(x) for x in pairs) and statistics.mean(x['head_abs_error_change'] for x in pairs)<=-.15 and sum(x['tail_strict_change'] for x in pairs)>=0 and sum(x['long_change'] for x in pairs)>=0 and sum(x['long_rmse_change'] for x in pairs)<0
            branch['directional_pass']=directional
            if not directional:branch['status']='directional_screen_failed';save();continue
            lo=evaluate(f'step{number}/candidate_low_wind',elo,ckpt,ckpt_sha,'retention',320,0,10,'sinusoid',64)
            if not (lo['strict']==64 and lo['full_gate'] and lo['falls']==0 and lo['crossing']==0 and lo['survived']==64 and lo['rmse']<=.1278):branch['status']='retention_failed';save();continue
            high=[]
            for seed in (210,211):
                if seed not in highbases:highbases[seed]=evaluate(f'reference_cascade_{seed}',ew,reference,REFERENCE_SHA,'walk',seed,40,43,'ou',32)
                c=evaluate(f'step{number}/candidate_cascade_{seed}',ehi,ckpt,ckpt_sha,'walk',seed,40,43,'ou',32)
                x=paired(highbases[seed],c);high.append(x);branch['comparisons'].append(dict(seed=seed,kind='cascade_vs_step81',**x));save()
            branch['status']='candidate_for_manual_review' if all(safety(x) and x['strict_change']>=0 for x in high) else 'high_wind_regression';save()
        state['status']='completed';state['eligible_steps']=[int(k) for k,v in state['branches'].items() if v['status']=='candidate_for_manual_review'];state.pop('active_job',None)
    except KeyboardInterrupt:state.update(status='interrupted');raise
    except BaseException as exc:state.update(status='error',error=repr(exc));raise
    finally:
        save();archive=out/'G1_step90_92_review.zip';temp=out/'review.tmp'
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'):z.write(f,f.relative_to(out))
        os.replace(temp,archive);print('STATUS:',state['status'],'\nREVIEW:',archive,flush=True)

if __name__=='__main__':main()
