#!/usr/bin/env python3
"""Mesh-only diagnostic: paired unsnapped and snapped trials at levels 4/5.
No flow solver, no production file edits, no relaxed acceptance gate.
"""
import argparse, datetime, hashlib, importlib.util, json, os, re, shutil, subprocess, zipfile
from pathlib import Path

SOURCE_SHA='654ac88720d49e4a1f8edf9f7ec07444f465e5bd035ad52a2530ae40f53412cf'

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def load_original(inp):
    p=inp/'g1_step101_robot_cfd.py'
    require(p.is_file(),f'Missing {p}')
    require(hashlib.sha256(p.read_bytes()).hexdigest()==SOURCE_SHA,'Original generator hash mismatch')
    spec=importlib.util.spec_from_file_location('step101_original',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def replace(s,old,new):
    require(s.count(old)==1,f'Dictionary anchor mismatch: {old}')
    return s.replace(old,new,1)

def configure(case,snap):
    p=case/'system/snappyHexMeshDict';s=p.read_text()
    s=replace(s,'addLayers false;','addLayers false;\nmergePatchFaces false;')
    s=replace(s,'snap true;',f'snap {str(snap).lower()};')
    s=replace(s,'snapControls { nSmoothPatch 5; tolerance 2.0; nSolveIter 50; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap true; explicitFeatureSnap false; multiRegionFeatureSnap false; }','snapControls { nSmoothPatch 8; tolerance 1.0; nSolveIter 100; nRelaxIter 10; nFeatureSnapIter 0; implicitFeatureSnap false; explicitFeatureSnap false; multiRegionFeatureSnap false; }')
    s=replace(s,'maxBoundarySkewness 20;','maxBoundarySkewness 4;')
    s=replace(s,'maxConcave 80;','maxConcave 45;')
    p.write_text(s)

def check(case):
    cmd=['checkMesh','-constant','-allGeometry','-allTopology','-writeSets','vtk','-write-edges']
    print('RUN',case.name,*cmd,flush=True)
    with (case/'log.checkMesh').open('w') as f:
        rc=subprocess.run(cmd,cwd=case,stdout=f,stderr=subprocess.STDOUT).returncode
    t=(case/'log.checkMesh').read_text()
    def num(pattern,cast=int):
        m=re.search(pattern,t,re.M|re.I);return cast(m.group(1)) if m else None
    finished=bool(re.search(r'^\s*End\s*$',t,re.M)) and not ('FOAM FATAL' in t)
    ok=bool(re.search(r'^\s*Mesh OK\.?\s*$',t,re.M))
    failed=num(r'Failed\s+(\d+)\s+mesh checks')
    parsed=finished and (ok or failed is not None)
    def count(pattern):
        n=num(pattern);return n if n is not None else (0 if parsed else None)
    d=dict(returncode=rc,completed=parsed,cells=num(r'^\s*cells:\s*(\d+)'),regions=num(r'Number of regions:\s*(\d+)'),failed_checks=failed if failed is not None else (0 if ok else None),concave_cells=count(r'Concave cells \(using face planes\) found, number of cells:\s*(\d+)'),underdetermined_cells=count(r'Cells with small determinant .*?number of cells:\s*(\d+)'),bad_edges=count(r'Detected\s+(\d+)\s+bad edges'),max_skewness=num(r'Max skewness\s*=\s*([\d.eE+-]+)',float),min_determinant=num(r'Cell determinant \(wellposedness\)\s*:\s*minimum:\s*([\d.eE+-]+)',float))
    d['mesh_gate_pass']=bool(rc==0 and parsed and ok and d['failed_checks']==0 and d['regions']==1 and d['bad_edges']==0 and not re.search(r'multiply connected \(shared edge\)',t,re.I))
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--input-dir',type=Path)
    p.add_argument('--levels',nargs='+',type=int,choices=(4,5),default=[4,5])
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();a.root=a.root.resolve();inp=(a.input_dir or a.root/'CFD/Step101_input').resolve()
    require(len(set(a.levels))==len(a.levels),'Duplicate levels')
    a.speed=20.;a.ti=.05;a.length_scale=.1;a.jobs=8;a.iterations=1500
    orig=load_original(inp)
    if not a.prepare_only:
        require('2412' in os.environ.get('WM_PROJECT_VERSION',''),'Source OpenFOAM v2412 first')
        require(all(shutil.which(c) for c in ['surfaceCheck','blockMesh','snappyHexMesh','checkMesh']),'Missing OpenFOAM executables')
    out=a.root/'CFD'/('Step101_mesh_stage_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    report={'scope':'mesh diagnosis only; no solver; same geometry and settings except snap switch','trials':[]}
    print('OUTPUT:',out,flush=True)
    try:
        for level in a.levels:
            for snap in (False,True):
                a.level=level;case=out/f'L{level}_{"snapped" if snap else "castellated"}';r={'name':case.name,'level':level,'snap':snap};report['trials'].append(r)
                try:
                    orig.generate(case,inp,a,180);configure(case,snap)
                    if a.prepare_only:r['status']='prepared_only';continue
                    orig.run(case,['surfaceCheck','constant/triSurface/robot.stl'],'log.surfaceCheck')
                    require('Surface is closed.' in (case/'log.surfaceCheck').read_text(),'Surface not closed')
                    orig.run(case,['blockMesh'],'log.blockMesh')
                    orig.run(case,['snappyHexMesh','-overwrite'],'log.snappyHexMesh')
                    r.update(check(case));r['status']='checked' if r['completed'] else 'check_error'
                except (RuntimeError,OSError,ValueError) as e:
                    r.update(status='command_error',error=str(e))
                print(json.dumps(r,indent=2),flush=True)
    finally:
        (out/'mesh_stage_report.json').write_text(json.dumps(report,indent=2))
        zpath=out/'Step101_mesh_stage_review.zip'
        with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if not f.is_file():continue
                if f.name.startswith('log.') or f.name in ('mesh_stage_report.json','case_metadata.json','snappyHexMeshDict','blockMeshDict') or 'postProcessing' in f.relative_to(out).parts or f.suffix.lower() in ('.vtk','.vtp','.vtu'):
                    z.write(f,f.relative_to(out))
        print('REVIEW:',zpath,flush=True)
if __name__=='__main__':main()
