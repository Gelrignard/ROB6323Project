#!/usr/bin/env python3
"""Exploratory 1080p videos including two seconds of physical collapse.
Uses the existing Step95 worker generator and annotation script. No campaign
numerical acceptance gate, no batch research audit, no training.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# Existing file, already installed on the laptop.
import g1_step95_retry_1080p as base

NAMES = {601:'Tailwind',602:'Crosswind_90',603:'Headwind',604:'Crosswind_270'}

def build_demo(source, steady=False):
    s = base.build_worker(source, steady)
    rep = base.rep
    s = rep(s, 'choices=(32,), default=32', 'choices=(1,), default=1')
    modes = '(0.,.15)' if steady else '(.15,0.)'
    s = rep(s, f'return [(70.,h,g,r) for h in headings for g in {modes} for r in range(4)]',
            f'return [(70., FIRST_HEADING, {0. if steady else .15}, 0)]')
    s = rep(s, 'T==3850 and N==32', 'T==3850 and N==1')
    # Retain existing dynamics, finite-state checks and initial reference samples.
    # Skip repeated numerical sampling and independent CPU comparisons.
    s = rep(s, 'sampled=set(range(5)) | set(range(100,a.steps,100))', 'sampled=set(range(5))')
    s = rep(s, 'if j==0 and self.k in (0,500,1000):', 'if False:  # no independent CPU comparison for demo')
    s = rep(s, "        if stats['gust_nonzero_control_steps']==0:raise RuntimeError('Prescribed gust path never exercised')\n", '')
    # No full-prefix snapshots every two seconds; immediate first-event log remains.
    s = rep(s, '                if (k+1)%100==0 or bool(new.any()) or k+1==a.steps:snapshot(k)', '                # No periodic research snapshots in demo mode.')
    start=s.index('                    by_direction=')
    end=s.index('\n',s.index("flush=True)",start))
    s=s[:start]+"                    print(f'[RAMP] t={(k+1)*.02:.2f}s nominal={min(70.,max(0.,k*.02-2.)):.2f} m/s first-fall detected={bool(first[0])}',flush=True)"+s[end:]
    s = rep(s, "result['screen_pass']=bool(result['live_numerical_pass'] and all(g['condition_pass'] for g in groups) and result['strict_success_count']/a.num_envs>=.95)",
            "result['screen_pass']=False; result['live_numerical_pass']=False; result['demo_only']=True; result['validation_note']='Exploratory recording; full numerical validation not performed.'")
    # Prevent physical teleport/reset during the first collapse. Initial reset is untouched.
    s = rep(s, '        def _reset_idx(self,ids):\n            result=super()._reset_idx(ids)',
            '        def _reset_idx(self,ids):\n'
            '            if getattr(self,"_demo_preserve_pose",False):\n'
            '                selected=torch.arange(self.num_envs,device=self.device)[ids] if isinstance(ids,slice) else e.tensor(ids)\n'
            '                if selected.numel():\n'
            '                    self._demo_suppressed_resets.append(int(self.k))\n'
            '                    return None\n'
            '            result=super()._reset_idx(ids)')
    s = rep(s, '        first_seen=np.zeros(a.num_envs,dtype=bool)',
            '        first_seen=np.zeros(a.num_envs,dtype=bool)\n'
            '        env._demo_suppressed_resets=[]\n'
            '        env._demo_preserve_pose=True\n'
            '        collapse_event_step=None\n'
            '        collapse_post_steps=100')
    s = rep(s, '                stats[\'gust_nonzero_control_steps\']+=',
            '                if collapse_event_step is not None and k>collapse_event_step+collapse_post_steps:\n'
            '                    env._demo_preserve_pose=False\n'
            '                stats[\'gust_nonzero_control_steps\']+=')
    s = rep(s, '                first_seen |= new',
            '                if bool(new.any()):\n'
            '                    collapse_event_step=k\n'
            '                first_seen |= new')
    s = rep(s, "                final=extra['final_obs']['policy'] if bool(done.any()) else None\n                _,obs=hist.advance(nxt['policy'],done,final)",
            "                history_done=torch.zeros_like(done) if env._demo_preserve_pose else done\n"
            "                final=extra['final_obs']['policy'] if bool(history_done.any()) else None\n"
            "                _,obs=hist.advance(nxt['policy'],history_done,final)")
    s = rep(s, "        result['video_requested']=a.video", 
            "        result['collapse_recording']=dict(post_steps=collapse_post_steps,first_event_step=collapse_event_step,suppressed_reset_steps=env._demo_suppressed_resets,pose_reset_deferred=True)\n"
            "        result['video_requested']=a.video")
    compile(s,'<demo_worker>','exec')
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--seeds',type=int,nargs='+',choices=list(NAMES),default=[601,602,603,604])
    p.add_argument('--steady',action='store_true',help='Steady ramp rather than OU gusts')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--video-python',type=Path,default=Path.home()/'g1_video_env/bin/python')
    a=p.parse_args(); root=a.root.resolve(); scripts=root/'G1script'; source=scripts/base.SOURCE
    if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seeds')
    text=build_demo(source.read_text(),a.steady)
    if a.dry_run:
        print('Generated worker compiled. One robot per direction. First fall + 2 seconds of actual motion. No post-run research audit.')
        for seed in a.seeds: print(seed,NAMES[seed], 'steady' if a.steady else 'OU gusts')
        return
    annot=scripts/'g1_annotate_collapse_1080p.py'
    if not a.video_python.is_file() or not annot.is_file():raise FileNotFoundError('Existing video Python or annotation script missing')
    out=root/'Shielding eval'/('Wind_collapse_demo_'+time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    worker=out/'demo_worker.py';worker.write_text(text)
    videos=root/'Presentation_videos/Wind_to_failure';videos.mkdir(parents=True,exist_ok=True)
    stamp=out.name.removeprefix('Wind_collapse_demo_'); failures=[]
    for seed in a.seeds:
        folder=out/f'seed_{seed}';folder.mkdir(); path=folder/'result.json'
        cmd=[sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--physical-archive',str(root/'Research_evidence/g1_physical_aero_audit.zip'),'--checkpoint',str(root/base.CKPT),'--checkpoint-sha256',base.CKPT_SHA,'--steps','3850','--num-envs','1','--seed',str(seed),'--wind-speeds','0','70','--wind-mode','ou','--controller','cascade','--pi-kp','.75','--pi-ki','.375','--wake-hz','500','--batch-limit','8','--first-heading',str(base.VIDEO_HEADINGS[seed]),'--output',str(path),'--video']
        print('\nRECORDING:',NAMES[seed],flush=True)
        with (folder/'run.log').open('w') as log:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                try:
                    for line in proc.stdout:
                        log.write(line);log.flush()
                        if line.startswith(('[RAMP]','[FIRST EVENT]','[VIDEO]')):print(line,end='',flush=True)
                    rc=proc.wait()
                except BaseException:
                    proc.terminate();proc.wait();raise
        if rc!=0:
            print(f'Worker exit {rc}; see {folder / "run.log"}. Continuing next direction.',flush=True); failures.append(seed);continue
        try:
            d=json.loads(path.read_text()); r=next(x for x in d['rollouts'] if x['env_id']==d['video_env_index'])
            print('First fall:',r['event_time_s'],'nominal:',r['nominal_wind_at_fall_mps'],'actual:',r['actual_reference_at_fall_mps'],flush=True)
            name=f'{NAMES[seed]}_{"Steady" if a.steady else "Gust"}_Collapse_{stamp}_1080p.mp4'
            subprocess.run([str(a.video_python),str(annot),'--run-dir',str(folder),'--crf','14','--output',str(videos/name)],check=True)
        except (OSError,ValueError,KeyError,StopIteration,subprocess.CalledProcessError) as e:
            print(f'Video processing failed for {seed}: {e}. Raw recording retained.',flush=True);failures.append(seed)
    print('Raw recordings:',out,'\nPresentation videos:',videos,flush=True)
    if failures:raise SystemExit(f'Incomplete directions: {failures}; see logs.')
if __name__=='__main__':main()
