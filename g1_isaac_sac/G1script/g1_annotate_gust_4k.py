#!/usr/bin/env python3
"""Step 93 standalone video overlay; never modifies evaluation inputs.
Requires numpy, opencv and ffmpeg/ffprobe. Assumes frame k corresponds to control step k.
"""
import argparse, hashlib, json, math, subprocess, shutil
from pathlib import Path
import cv2
import numpy as np

# Edit these settings to customize the presentation. BGR colors (OpenCV).
S=2
W,H=1920*S,1080*S
BG=(24,20,17); PANEL=(44,37,29); WHITE=(245,245,245); MUTED=(180,176,165)
CYAN=(255,220,70); ORANGE=(70,165,255); GREEN=(100,220,105); BLUE=(255,150,75)
FONT=cv2.FONT_HERSHEY_SIMPLEX

def pt(p): return tuple(int(x*S) for x in p)
def txt(im,s,x,y,size=.7,color=WHITE,weight=1):
    cv2.putText(im,str(s),pt((x,y)),FONT,size*S,color,weight*S,cv2.LINE_AA)
def line(im,a,b,c,w=1): cv2.line(im,pt(a),pt(b),c,w*S,cv2.LINE_AA)
def rect(im,a,b,c): cv2.rectangle(im,pt(a),pt(b),c,-1)
def arrow(im,a,b,c,w,tipLength): cv2.arrowedLine(im,pt(a),pt(b),c,w*S,cv2.LINE_AA,tipLength=tipLength)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def check(c,msg):
    if not c:raise SystemExit(msg)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True,help='seed folder containing result.json, result.npz and result_videos')
    p.add_argument('--video',type=Path,help='explicit video if folder has multiple clips')
    p.add_argument('--output',type=Path,help='MP4 or PNG with --preview')
    p.add_argument('--preview',type=float,help='save one frame at this video time (seconds)')
    p.add_argument('--crf',type=int,default=16,choices=range(0,52),metavar='0..51')
    a=p.parse_args(); root=a.run_dir.resolve(); d=json.loads((root/'result.json').read_text()); npz=root/'result.npz'
    check(sha(npz)==d['npz_sha256'],'NPZ hash mismatch; refusing mismatched telemetry.')
    check(d.get('video_requested') and d.get('video_env_index') is not None,'No recorded environment in result.json.')
    i=int(d['video_env_index']); seed=d['settings']['seed']; fps=float(d['video_fps']); n=int(d['settings']['steps']); dt=.02
    check(abs(fps*dt-1)<1e-8,'Expected one frame per 20-ms control step.')
    choices=list((root/'result_videos').rglob('*.mp4'))
    check(a.video is not None or len(choices)==1,'Specify --video with the matching original MP4 (found %d clips).'%len(choices))
    video=(a.video or choices[0]).resolve()
    check(video.is_file(),'Video not found.')
    r=next(r for r in d['rollouts'] if r['env_id']==i); heading=int(r['heading_deg']); valid=int(r['valid_steps'])
    out=(a.output or root/(f'annotated_seed{seed}_{heading}deg'+('.png' if a.preview is not None else '.mp4'))).resolve()
    check(out.suffix.lower()==('.png' if a.preview is not None else '.mp4'),'Use PNG for preview; MP4 otherwise.')
    check(not out.exists(),'Output already exists; choose a new path.')
    out.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video)); check(cap.isOpened(),'Cannot decode video.')
    check((round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))==(2560,1440),'Expected native 2560x1440 source; use original overlay for 720p clips.')
    check(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.001,'Video frame count/FPS mismatch.')
    with np.load(npz,allow_pickle=False) as z:
        cond=z['conditions'][i];check(int(cond[1])==heading and abs(float(cond[2])-r['gust_fraction'])<1e-6,'Condition mismatch.')
        wind=z['control_wind_reference_world_mps'][:,i]; torso=np.linalg.norm(z['control_wind_torso_world_mps'][:,i],axis=1)
        force=z['control_wind_net_force_world_n'][:,i]; nom=z['control_wind_target_mps'][:,i]
        vel=z['control_root_lin_vel_b_mps'][:,i]; yaw=z['control_root_yaw_rad'][:,i]; pi=z['control_pi_reference_vx'][:,i]; lean=z['control_lean_deg'][:,i]
        fall=z['control_fall'][:,i]; timeout=z['control_timeout'][:,i]
    actual=np.linalg.norm(wind,axis=1); fmag=np.linalg.norm(force,axis=1); vx=np.cos(yaw)*vel[:,0]-np.sin(yaw)*vel[:,1]
    check(all(len(x)==n for x in (wind,torso,force,nom,vx,pi,lean,fall,timeout)),'Telemetry length mismatch.')
    check(all(np.isfinite(x).all() for x in (wind[:valid],torso[:valid],force[:valid],nom[:valid],vx[:valid],pi[:valid],lean[:valid])),'Non-finite valid telemetry.')
    event=np.flatnonzero(fall|timeout); end=int(event[0]) if len(event) else n
    check(valid==end,'First-episode valid length mismatch.')
    direction={0:'TAILWIND',90:'+Y CROSSWIND',180:'HEADWIND',270:'-Y CROSSWIND'}[heading]
    check('gust_pulses' in d,'Expected Step 94 gust-only evaluation.')
    mode='ISOLATED WIND GUSTS'
    base=np.full((H,W,3),BG,np.uint8)
    txt(base,'WIND-RESISTANT HUMANOID LOCOMOTION',24,54,1.25,WHITE,2)
    txt(base,f'Unitree G1  |  {direction}  /  {mode}',26,99,.83,MUTED,2)
    rect(base,(1328,135),(1895,1019),PANEL)
    # Graph keeps full width of source; only elapsed valid samples are displayed.
    gx,gy,gw,gh=78,1000,1200,105
    txt(base,'REFERENCE WIND HISTORY  (m/s at 10 m)',25,883,.7,WHITE,2)
    for v in (0,20,43):
        y=gy-round(gh*v/43);line(base,(gx,y),(gx+gw,y),(65,60,54));txt(base,v,28,y+5,.5,MUTED)
    for t in (0,10,20,30,40,50):
        x=gx+round(gw*t/(n*dt));txt(base,t,x-9,1025,.5,MUTED)
    txt(base,'Simulation time (s)',555,1054,.55,MUTED)
    txt(base,'Prescribed',875,883,.6,MUTED);txt(base,'Actual reference',1000,883,.6,CYAN)
    txt(base,'Scene arrows: green = command; blue = current velocity',26,126,.58,WHITE)
    txt(base,'TOP-DOWN WORLD FRAME',1352,674,.7,WHITE,2)
    txt(base,'Cyan: airflow    Orange: net force',1352,706,.6,MUTED)
    txt(base,'Arrow lengths normalized independently',1352,1000,.52,MUTED)
    center=(1611,850)
    line(base,(1380,850),(1840,850),(86,78,66));line(base,(1611,735),(1611,965),(86,78,66))
    arrow(base,(1611,850),(1765,850),GREEN,2,tipLength=.15)
    txt(base,'+X goal',1768,837,.5,GREEN);txt(base,'+Y',1622,752,.5,MUTED)
    def render(frame,k):
        img=base.copy(); h,w=frame.shape[:2]; scale=min(1,1280*S/w,720*S/h); nw,nh=round(w*scale),round(h*scale)
        view=frame if (nw,nh)==(w,h) else cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_AREA)
        xx=24*S+(1280*S-nw)//2; yy=135*S+(720*S-nh)//2;img[yy:yy+nh,xx:xx+nw]=view
        t=(k+1)*dt;txt(img,f'{t:05.2f} / {n*dt:.0f} s',1352,185,1.18,WHITE,2)
        txt(img,'Target walking speed: 0.50 m/s',1352,221,.62,MUTED)
        if k<end:
            rows=[('Prescribed gust',f'{nom[k]:.1f} m/s',MUTED),('Actual reference (10 m)',f'{actual[k]:.1f} m/s',CYAN),('Torso-level wind',f'{torso[k]:.1f} m/s',CYAN),('Net aero force',f'{fmag[k]:.1f} N',ORANGE),('World forward speed',f'{vx[k]:.2f} m/s',WHITE),('PI reference',f'{pi[k]:.2f} m/s',GREEN),('Body lean',f'{lean[k]:.1f} deg',WHITE)]
            for j,(lab,val,col) in enumerate(rows):
                y=270+j*48;txt(img,lab,1352,y,.65,MUTED);txt(img,val,1685,y,.77,col,2)
            for vec,col,shift in ((wind[k],CYAN,-6),(force[k],ORANGE,6)):
                xy=np.asarray(vec[:2]); mag=float(np.linalg.norm(xy));
                if mag>1e-3:
                    start=(center[0],center[1]+shift); length=95 if col==CYAN else 72; dx,dy=xy/mag*length
                    arrow(img,start,(round(start[0]+dx),round(start[1]-dy)),col,5,tipLength=.22)
            msg=('HORIZON COMPLETE - NO FALL' if k==n-1 else 'NO FALL DETECTED')
            txt(img,'GUST ACTIVE' if nom[k]>1e-5 else 'CALM / RECOVERY',1352,650,.57,CYAN if nom[k]>1e-5 else MUTED,1)
            txt(img,msg,1352,622,.72,GREEN,2)
        else:
            txt(img,'FIRST EPISODE ENDED',1352,295,1.0,ORANGE,2);txt(img,f'{"FALL" if fall[end] else "TIMEOUT"} at {(end+1)*dt:.2f} s',1352,345,.8,ORANGE,2)
            txt(img,'Later/reset telemetry excluded',1352,390,.68,MUTED)
        last=min(k+1,end); idx=np.arange(last); x=gx+np.rint(gw*idx/n).astype(int)
        for val,col in ((nom,MUTED),(actual,CYAN)):
            y=gy-np.rint(gh*np.clip(val[:last],0,43)/43).astype(int)
            pts=np.column_stack([x,y]).astype(np.int32)
            if len(pts)>1:cv2.polylines(img,[pts*S],False,col,2*S,cv2.LINE_AA)
        # Capped graph applies only to capped run; uncapped handled explicitly below.
        return img
    check(d['gust_pulses']['cap_gusts'],'Expected capped 43 m/s pulses.')
    if a.preview is not None:
        check(0<=a.preview<n*dt,'Preview outside duration.');k=round(a.preview*fps);k=min(k,n-1);cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,frame=cap.read();check(ok,'Cannot read preview frame.');check(cv2.imwrite(str(out),render(frame,k)),'Could not write preview.');cap.release();print(out);return
    check(shutil.which('ffmpeg'),'Install ffmpeg first.')
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{W}x{H}','-framerate',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf',str(a.crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    success=False
    try:
        for k in range(n):
            ok,frame=cap.read();check(ok,f'Video ended at frame {k}.');proc.stdin.write(render(frame,k).tobytes())
            if (k+1)%250==0:print(f'{k+1}/{n} frames',flush=True)
        proc.stdin.close();check(proc.wait()==0,'FFmpeg failed.');success=True
    finally:
        cap.release()
        if proc.poll() is None:proc.kill();proc.wait()
        if not success:out.unlink(missing_ok=True)
    print(out)
if __name__=='__main__':main()
