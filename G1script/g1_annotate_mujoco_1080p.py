#!/usr/bin/env python3
"""Isaac-style 1080p dashboard for Step96C ramp and Step97 navigation MP4s.
Offline only: no simulator, GPU, training, or changes to input files.
Requires numpy, opencv-python, ffmpeg. CSV row k corresponds to video frame k.
"""
import argparse, csv, json, math, shutil, subprocess
from pathlib import Path
import cv2
import numpy as np

W,H=1920,1080
BG=(24,20,17); PANEL=(44,37,29); WHITE=(245,245,245); MUTED=(180,176,165)
CYAN=(255,220,70); ORANGE=(70,165,255); GREEN=(100,220,105); GRID=(65,60,54)
FONT=cv2.FONT_HERSHEY_SIMPLEX

def check(ok,msg):
    if not ok: raise SystemExit(msg)
def txt(im,s,x,y,size=.7,col=WHITE,weight=1):
    cv2.putText(im,str(s),(int(x),int(y)),FONT,size,col,weight,cv2.LINE_AA)
def line(im,a,b,c,w=1):cv2.line(im,tuple(map(int,a)),tuple(map(int,b)),c,w,cv2.LINE_AA)
def rect(im,a,b,c):cv2.rectangle(im,a,b,c,-1)
def arrow(im,p,v,length,c):
    v=np.asarray(v)[:2];n=np.linalg.norm(v)
    if n>1e-3:
        dx,dy=v/n*length;q=(round(p[0]+dx),round(p[1]-dy));cv2.arrowedLine(im,p,q,c,4,cv2.LINE_AA,tipLength=.23)
def readcsv(p):
    with p.open(newline='') as f:
        reader=csv.DictReader(f); rows=list(reader)
    check(bool(rows),f'Empty {p.name}')
    return {k:np.array([float(r[k]) for r in rows],dtype=float) for k in reader.fieldnames}

def load(root):
    c=json.loads((root/'configuration.json').read_text());r=json.loads((root/'result.json').read_text());t=readcsv(root/'telemetry.csv');w=readcsv(root/'wind.csv')
    nav='goal_distance_m' in t
    check(not r.get('runtime_error') and not r.get('video_error'),'Run reported a simulation/video error; inspect result.json first.')
    dt=float(c['control_dt']);fps=1/dt;n=len(t['time_s'])
    check(abs(fps-50)<1e-6,'Expected 50 Hz telemetry.')
    check(len(w['time_s'])==n and np.allclose(t['time_s'],w['time_s'],rtol=0,atol=1e-6),'Wind and locomotion timestamps differ.')
    check(np.allclose(t['time_s'],np.arange(1,n+1)*dt,rtol=0,atol=1e-6),'Unexpected telemetry time grid.')
    check(all(np.isfinite(v).all() for v in list(t.values())+list(w.values())),'Non-finite telemetry.')
    check(int(r['video_frames'])==n,'Recorded frame count does not match telemetry.')
    wind=np.column_stack([w['wind_'+k] for k in 'xyz']);force=np.column_stack([w['force_'+k+'_n'] for k in 'xyz'])
    actual=w['actual_mps' if nav else 'actual_reference_mps'];nom=w['target_mps' if nav else 'nominal_reference_mps']
    check(np.allclose(np.linalg.norm(wind,axis=1),actual,rtol=1e-6,atol=1e-6),'Wind magnitude mismatch.')
    events=np.flatnonzero(t['fallen']);fall=int(events[0]) if len(events) else None
    check((fall is None)==(r['fall_time_s'] is None),'Fall flag mismatch.')
    if fall is not None:check(abs(t['time_s'][fall]-float(r['fall_time_s']))<1e-6,'Fall timestamp mismatch.')
    return c,r,t,w,nav,dt,fps,n,wind,force,actual,nom,fall

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--video',type=Path);p.add_argument('--output',type=Path);p.add_argument('--preview',type=float);p.add_argument('--last-seconds',type=float,help='Keep this much live footage before the fall, or before clip end if no fall. Default: full recording.');p.add_argument('--crf',type=int,default=14,choices=range(0,52),metavar='0..51');a=p.parse_args()
    root=a.run_dir.resolve();c,r,t,w,nav,dt,fps,n,wind,force,actual,nom,fall=load(root)
    video=(a.video or root/('navigation_1080p.mp4' if nav else 'wind_1080p.mp4')).resolve();out=(a.output or root/('isaac_style_preview.png' if a.preview is not None else 'isaac_style_1080p.mp4')).resolve()
    check(out.suffix.lower()==('.png' if a.preview is not None else '.mp4'),'Output extension must match requested mode.');check(not out.exists(),'Output exists; choose a new path.');check(video.is_file(),'Missing original MP4.');out.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video));check(cap.isOpened(),'Cannot decode original MP4.');check(abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.001 and round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n,'Video FPS/frame count differs from telemetry; refusing to guess alignment.')
    check((round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))==(1920,1080),'Expected 1920x1080 source.')
    # Same visual vocabulary as the Isaac Lab annotator. Do not imply measured local airflow:
    # reference speed is logged; pelvis-height ambient speed is a shear-law estimate only.
    local=actual*(np.maximum(t['pelvis_height_m'],.25)/10.)**.14
    fmag=np.linalg.norm(force,axis=1);ceiling=max(1.,float(c['max_reference_wind_mps']),float(max(actual)),float(max(nom)))
    total=n*dt;start=0;stop=n if fall is None else min(n,fall+1+round(2*fps))
    if a.last_seconds is not None:
        check(math.isfinite(a.last_seconds) and a.last_seconds>0,'--last-seconds must be positive.')
        start=max(0,(fall+1 if fall is not None else stop)-round(a.last_seconds*fps))
    base=np.full((H,W,3),BG,np.uint8);txt(base,'WIND-RESISTANT HUMANOID LOCOMOTION',24,54,1.25,WHITE,2)
    if nav:sub='Unitree G1  |  MuJoCo  /  A TO B NAVIGATION'
    else:sub=f'Unitree G1  |  MuJoCo  /  '+{0:'TAILWIND',90:'+Y CROSSWIND',180:'HEADWIND',270:'-Y CROSSWIND'}.get(int(c['heading_deg']),'WIND')+(' / OU GUSTS' if c['gust'] else ' / STEADY RAMP')
    txt(base,sub,26,99,.83,MUTED,2);txt(base,'Frozen SAC + feedback  |  Wind and force arrows shown in world frame',26,126,.58,WHITE)
    rect(base,(1328,135),(1895,1019),PANEL)
    gx,gy,gw,gh=78,1000,1200,105
    txt(base,'REFERENCE WIND HISTORY  (m/s at 10 m)',25,883,.7,WHITE,2);txt(base,'Target' if nav else 'Nominal',875,883,.6,MUTED);txt(base,'Actual reference',1000,883,.6,CYAN)
    for v in np.linspace(0,ceiling,5):
        y=gy-round(gh*v/ceiling);line(base,(gx,y),(gx+gw,y),GRID);txt(base,f'{v:g}',20,y+5,.45,MUTED)
    for v in np.linspace(0,total,6):
        x=gx+round(gw*v/total);txt(base,f'{v:.1f}',x-12,1025,.5,MUTED)
    txt(base,'Simulation time (s)',555,1054,.55,MUTED)
    txt(base,'TOP-DOWN WORLD FRAME',1352,674,.7,WHITE,2);txt(base,'Cyan: airflow    Orange: net force',1352,706,.6,MUTED)
    if nav:
        path=np.asarray(c['path'],float);origin=np.asarray(c['start'],float);goal=np.asarray(c['goal'],float);boxes=c['obstacles'];pos=np.column_stack([t['x_m'],t['y_m']]);trajectory=np.vstack([origin,pos]);allpts=[*path,*trajectory]
        for x,y,hx,hy in boxes:allpts.extend([[x-hx,y-hy],[x+hx,y+hy]])
        bounds=np.asarray(allpts);lo=bounds.min(0)-.6;hi=bounds.max(0)+.6;center=(lo+hi)/2;scale=min(490/max(hi[0]-lo[0],1),225/max(hi[1]-lo[1],1))
        def pix(p):return (round(1611+(p[0]-center[0])*scale),round(850-(p[1]-center[1])*scale))
        for x,y,hx,hy in boxes:rect(base,pix((x-hx,y+hy)),pix((x+hx,y-hy)),(85,125,170))
        cv2.polylines(base,[np.asarray([pix(p) for p in path],np.int32)],False,GREEN,2,cv2.LINE_AA)
        for v,label in ((origin,'A'),(goal,'B')):
            px=pix(v);cv2.circle(base,px,6,GREEN,-1);txt(base,label,px[0]-5,px[1]-10,.5,WHITE,2)
        txt(base,'Green: route    White: actual path',1352,1000,.52,MUTED)
    else:
        center=(1611,850);line(base,(1380,850),(1840,850),GRID);line(base,(1611,735),(1611,965),GRID)
        arrow(base,center,(1,0),154,GREEN);txt(base,'+X goal',1768,837,.5,GREEN);txt(base,'+Y',1622,752,.5,MUTED);txt(base,'Arrow lengths normalized independently',1352,1000,.52,MUTED)
    def render(frame,k):
        img=base.copy();img[135:855,24:1304]=cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)
        txt(img,f'{t["time_s"][k]:05.2f} / {total:.1f} s',1352,185,1.05,WHITE,2);txt(img,f'Target walking speed: {float(c.get("target_speed_mps",.5)):.2f} m/s',1352,221,.62,MUTED)
        # Event metrics remain visible while actual post-fall frames continue.
        j=min(k,fall) if fall is not None else k
        rows=[('Wind target' if nav else 'Nominal reference',f'{nom[j]:.1f} m/s',MUTED),('Actual reference (10 m)',f'{actual[j]:.1f} m/s',CYAN),('Pelvis ambient (est.)',f'{local[j]:.1f} m/s',CYAN),('Net aero force',f'{fmag[j]:.1f} N',ORANGE),('Planar walking speed' if nav else 'World forward speed',f'{math.hypot(t["vx_mps"][j],t["vy_mps"][j]) if nav else t["world_vx_mps"][j]:.2f} m/s',WHITE),('Command forward',f'{t["cmd_vx"][j]:.2f} m/s',GREEN),('Distance to goal' if nav else 'Body lean',f'{t["goal_distance_m"][j]:.2f} m' if nav else f'{t["lean_deg"][j]:.1f} deg',WHITE)]
        for h,(lab,val,col) in enumerate(rows):
            y=270+h*48;txt(img,lab,1352,y,.65,MUTED);txt(img,val,1685,y,.77,col,2)
        if fall is not None and k>=fall:
            txt(img,f'FALL DETECTED  |  {t["time_s"][fall]:.2f} s',1352,616,.73,ORANGE,2);txt(img,'Metrics at detection; live collapse',1352,641,.53,MUTED)
        elif nav and r.get('goal_reached') and k==n-1:txt(img,'GOAL REACHED',1352,622,.85,GREEN,2)
        elif nav and np.any(t['obstacle_contact'][:k+1]):txt(img,'OBSTACLE CONTACT RECORDED',1352,622,.63,ORANGE,2)
        elif k==n-1:txt(img,'TIME LIMIT - NO FALL',1352,622,.72,GREEN,2)
        else:txt(img,'NAVIGATING' if nav else 'NO FALL DETECTED',1352,622,.72,GREEN,2)
        if nav:
            cv2.polylines(img,[np.asarray([pix(p) for p in trajectory[:k+2]],np.int32)],False,WHITE,2,cv2.LINE_AA);center=pix(pos[k]);cv2.circle(img,center,6,WHITE,-1)
            arrow(img,center,wind[k],44,CYAN);arrow(img,center,force[k],32,ORANGE)
        else:
            arrow(img,(1611,844),wind[k],95,CYAN);arrow(img,(1611,856),force[k],72,ORANGE)
        idx=np.arange(k+1);x=gx+np.rint(gw*(idx+1)/n).astype(int)
        for vals,col in ((nom,MUTED),(actual,CYAN)):
            y=gy-np.rint(gh*vals[:k+1]/ceiling).astype(int);pts=np.column_stack([x,y]).astype(np.int32)
            if len(pts)>1:cv2.polylines(img,[pts],False,col,2,cv2.LINE_AA)
        return img
    if a.preview is not None:
        check(0<=a.preview<stop*dt,'Preview outside recorded clip.');k=min(stop-1,round(a.preview*fps));cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,frame=cap.read();check(ok,'Cannot decode preview frame.');check(cv2.imwrite(str(out),render(frame,k)),'PNG write failed.');cap.release();print(out);return
    check(shutil.which('ffmpeg'),'Install ffmpeg first.');cap.set(cv2.CAP_PROP_POS_FRAMES,start);check(round(cap.get(cv2.CAP_PROP_POS_FRAMES))==start,'Video seek mismatch.')
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pixel_format','bgr24','-video_size','1920x1080','-framerate','50','-i','-','-an','-c:v','libx264','-preset','fast','-crf',str(a.crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    success=False
    try:
        for k in range(start,stop):
            ok,frame=cap.read();check(ok,f'Video ended at frame {k}.');proc.stdin.write(render(frame,k).tobytes())
        proc.stdin.close();check(proc.wait()==0,'FFmpeg failed.');success=True
    finally:
        cap.release()
        if proc.poll() is None:proc.kill();proc.wait()
        if not success:out.unlink(missing_ok=True)
    print(f'{out} | {stop-start} live frames | {(stop-start)*dt:.2f} s | no freeze frames')
if __name__=='__main__':main()
