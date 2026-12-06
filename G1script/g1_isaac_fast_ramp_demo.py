#!/usr/bin/env python3
"""Short 1080p Isaac Lab wind ramp clips using the existing collapse demo.
No training, research acceptance gate, or edits to installed source files.
Requires g1_wind_collapse_demo.py, g1_step95_retry_1080p.py and
 g1_annotate_collapse_1080p.py in the same G1script directory.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path
import g1_wind_collapse_demo as collapse
base=collapse.base
rep=base.rep


def build_worker(source, seconds, maximum, rate, steady):
    steps=round(seconds*50)
    s=collapse.build_demo(source,steady)
    s=rep(s,'CAP_GUSTS=True','CAP_GUSTS=True\nDEMO_STEPS='+str(steps)+'\nDEMO_CAP='+repr(float(maximum))+'\nDEMO_RATE='+repr(float(rate)))
    s=rep(s,'np.clip(np.arange(steps,dtype=np.float64)*.02-2.,0.,70.)','np.clip((np.arange(steps,dtype=np.float64)*.02-2.)*DEMO_RATE,0.,DEMO_CAP)')
    s=rep(s,'return [(70., FIRST_HEADING,','return [(DEMO_CAP, FIRST_HEADING,')
    s=rep(s,'steps=3850,mode=','steps=DEMO_STEPS,mode=')
    s=rep(s,'70./np.maximum(norm,1e-12)','DEMO_CAP/np.maximum(norm,1e-12)')
    s=rep(s,'T==3850 and N==1','T==DEMO_STEPS and N==1')
    s=rep(s,'>70.0002','>DEMO_CAP+0.0002')
    s=rep(s,'choices=(3850,), default=3850','choices=(DEMO_STEPS,), default=DEMO_STEPS')
    s=rep(s,'default=[0.,70.]','default=[0.,DEMO_CAP]')
    s=rep(s,"if sorted(a.wind_speeds)!=[0.,70.] or a.wind_mode!='ou':p.error('Ramp requires [0,70] and OU mode')","if sorted(a.wind_speeds)!=[0.,DEMO_CAP] or a.wind_mode!='ou':p.error('Ramp requires [0,DEMO_CAP] and OU mode')")
    s=rep(s,'cfg.episode_length_s=79.','cfg.episode_length_s=DEMO_STEPS*.02+2.')
    # Same nominal ramp for actual simulation input and event/report labels.
    for var in ('idx','k'):
        old=f'min(70.,max(0.,{var}*.02-2.))';new=f'min(DEMO_CAP,max(0.,({var}*.02-2.)*DEMO_RATE))'
        expected=1 if var=='idx' else 2
        base.require(s.count(old)==expected,'Unexpected nominal anchor count')
        s=s.replace(old,new)
    s=rep(s,'strict=bool(survived and forward>=.4 and rmse<=.25 and wrmse<=.25 and height>=.65 and 30.8-1e-6<=progress<=46.2+1e-6 and abs(lateral)<=.5 and heading_err<=10 and cross==0)','strict=False  # exploratory clip, no walking acceptance claim')
    s=rep(s,'ramp_rate_mps_per_s=1.,hold_s=5.,ceiling_mps=70.,cap_gusts=CAP_GUSTS,episode_horizon_s=77.','ramp_rate_mps_per_s=DEMO_RATE,hold_s=max(0.,DEMO_STEPS*.02-2.-DEMO_CAP/DEMO_RATE),ceiling_mps=DEMO_CAP,cap_gusts=CAP_GUSTS,episode_horizon_s=DEMO_STEPS*.02')
    compile(s,'<short_worker>','exec')
    return s


def build_annotator(s):
    s=rep(s,"check(ceiling==70 and d['ramp']['cap_gusts'],'Expected capped 70 m/s ramp.')","check(0<ceiling<=70 and d['ramp']['cap_gusts'],'Expected capped ramp.')")
    s=rep(s,'for v in (0,20,40,60,70):','for v in sorted(set([0, *range(10,int(ceiling),10), ceiling])):')
    s=rep(s,'txt(base,v,28,y+5,.5,MUTED)','txt(base,f"{v:g}",28,y+5,.5,MUTED)')
    s=rep(s,'for t in (0,10,20,30,40,50,60,70,77):','for t in sorted(set([0,*range(2,int(n*dt),2),n*dt])):')
    s=rep(s,'txt(base,t,x-9,1025,.5,MUTED)','txt(base,f"{t:g}",x-9,1025,.5,MUTED)')
    s=rep(s,"txt(img,'70 m/s CEILING REACHED - NO FALL',48,179,1.0,GREEN,2)","txt(img,'HORIZON COMPLETE - NO FALL',48,179,1.0,GREEN,2)")
    s=rep(s,'start=max(0,end-round(10*fps))','start=0')
    # No synthetic freeze frames; preserve all live frames through collapse.
    s=rep(s,'        if not is_fall:\n            card=final_card(frame).tobytes()\n            for _ in range(round(2*fps)):proc.stdin.write(card)\n','')
    s=rep(s,"render(frame,k) if is_fall or k!=end-1 else final_card(frame)","render(frame,k)")
    compile(s,'<short_annotator>','exec')
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--seeds',type=int,nargs='+',choices=list(collapse.NAMES),default=list(collapse.NAMES))
    p.add_argument('--max-wind',type=float,choices=[43.,70.],default=43.)
    p.add_argument('--ramp-rate',type=float,help='m/s per second; default 6 at 43 m/s, 10 at 70 m/s')
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--steady',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--video-python',type=Path,default=Path.home()/'g1_video_env/bin/python')
    a=p.parse_args(); rate=a.ramp_rate if a.ramp_rate is not None else (6. if a.max_wind==43 else 10.)
    if not math.isfinite(a.seconds) or not 3<=a.seconds<=30 or abs(a.seconds*50-round(a.seconds*50))>1e-7:p.error('seconds must be 3–30 and a multiple of 0.02')
    if not math.isfinite(rate) or rate<=0:p.error('ramp-rate must be positive and finite')
    if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seeds')
    root=a.root.resolve();scripts=root/'G1script';src=scripts/base.SOURCE
    base.require(base.sha(src)==base.SOURCE_SHA,'Original evaluator source hash mismatch')
    worker_text=build_worker(src.read_text(),a.seconds,a.max_wind,rate,a.steady)
    annot_text=build_annotator((scripts/'g1_annotate_collapse_1080p.py').read_text())
    plan=dict(seconds=a.seconds,steps=round(a.seconds*50),max_reference_mps=a.max_wind,rate_mps_per_s=rate,nominal_ceiling_time_s=2+a.max_wind/rate,mode='steady' if a.steady else 'OU gusts',seeds=a.seeds,headings=[base.VIDEO_HEADINGS[i] for i in a.seeds],resolution=[1920,1080],fps=50,collapse_seconds=2,freeze_frames=False)
    print(json.dumps(plan,indent=2),flush=True)
    if a.dry_run:return
    base.require(a.video_python.is_file(),'Missing video Python: '+str(a.video_python))
    out=root/'Shielding eval'/('Isaac_fast_ramp_'+time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    worker=out/'demo_worker.py';worker.write_text(worker_text)
    annot=out/'annotate_short.py';annot.write_text(annot_text)
    videos=root/'Presentation_videos'/'Isaac_Fast_Ramp'/out.name;videos.mkdir(parents=True,exist_ok=False)
    failures=[]
    for seed in a.seeds:
        folder=out/f'seed_{seed}';folder.mkdir();path=folder/'result.json'
        cmd=[sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--physical-archive',str(root/'Research_evidence/g1_physical_aero_audit.zip'),'--checkpoint',str(root/base.CKPT),'--checkpoint-sha256',base.CKPT_SHA,'--steps',str(plan['steps']),'--num-envs','1','--seed',str(seed),'--wind-speeds','0',str(a.max_wind),'--wind-mode','ou','--controller','cascade','--pi-kp','.75','--pi-ki','.375','--wake-hz','500','--batch-limit','8','--first-heading',str(base.VIDEO_HEADINGS[seed]),'--output',str(path),'--video']
        print('\nRECORDING:',collapse.NAMES[seed],flush=True)
        with (folder/'run.log').open('w') as log:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                try:
                    for line in proc.stdout:
                        log.write(line);log.flush()
                        if line.startswith(('[RAMP]','[FIRST EVENT]','[VIDEO]')):print(line,end='',flush=True)
                    rc=proc.wait()
                except BaseException:
                    proc.terminate();proc.wait();raise
        if rc:
            print(f'Worker exit {rc}: {folder / "run.log"}',flush=True);failures.append(seed);continue
        name=f'{collapse.NAMES[seed]}_{a.max_wind:g}mps_{"Steady" if a.steady else "Gust"}_1080p.mp4'
        try:
            subprocess.run([str(a.video_python),str(annot),'--run-dir',str(folder),'--crf','14','--output',str(videos/name)],check=True)
        except subprocess.CalledProcessError:
            print('Annotation failed; raw video retained:',folder,flush=True);failures.append(seed)
    print('Raw recordings:',out,'\nPresentation videos:',videos,flush=True)
    if failures:raise SystemExit(f'Incomplete directions: {failures}; see logs.')
if __name__=='__main__':main()
