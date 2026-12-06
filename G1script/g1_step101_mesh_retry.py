#!/usr/bin/env python3
"""Step 101B retry: bounded mesh trials, strict independent checkMesh gate.
Uses the original unmodified Step101 generator and its verified STL.
"""
import argparse, datetime, hashlib, importlib.util, json, os, re, shutil, zipfile
from pathlib import Path

SOURCE_SHA='654ac88720d49e4a1f8edf9f7ec07444f465e5bd035ad52a2530ae40f53412cf'
TRIALS=[
 dict(name='A_conservative_L4',level=4,tolerance=1.0,smooth=8,feature=False),
 dict(name='B_conservative_L5',level=5,tolerance=1.0,smooth=8,feature=False),
 dict(name='C_feature_L5',level=5,tolerance=1.5,smooth=10,feature=True),
]

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def load_original(inp):
    p=inp/'g1_step101_robot_cfd.py'
    require(p.is_file(),f'Missing {p}')
    require(hashlib.sha256(p.read_bytes()).hexdigest()==SOURCE_SHA,'Original generator hash mismatch; keep original Step101 package unchanged')
    spec=importlib.util.spec_from_file_location('step101_original',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def replace_once(s,old,new):
    require(s.count(old)==1,f'Dictionary anchor mismatch: {old}')
    return s.replace(old,new,1)

def configure(case,trial):
    p=case/'system/snappyHexMeshDict';s=p.read_text()
    s=replace_once(s,'addLayers false;','addLayers false;\nmergePatchFaces false;')
    old='snapControls { nSmoothPatch 5; tolerance 2.0; nSolveIter 50; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap true; explicitFeatureSnap false; multiRegionFeatureSnap false; }'
    feature=str(trial['feature']).lower()
    nfeat=15 if trial['feature'] else 0
    new=f"snapControls {{ nSmoothPatch {trial['smooth']}; tolerance {trial['tolerance']}; nSolveIter 100; nRelaxIter 10; nFeatureSnapIter {nfeat}; implicitFeatureSnap {feature}; explicitFeatureSnap false; multiRegionFeatureSnap false; }}"
    s=replace_once(s,old,new)
    s=replace_once(s,'maxBoundarySkewness 20;','maxBoundarySkewness 4;')
    s=replace_once(s,'maxConcave 80;','maxConcave 45;')
    p.write_text(s)

def mesh_pass(log):
    return (bool(re.search(r'^\s*Mesh OK\.?\s*$',log,re.M))
            and not re.search(r'Failed\s+[1-9]\d*\s+mesh checks',log,re.I)
            and not re.search(r'Detected\s+[1-9]\d*\s+bad edges',log,re.I)
            and not re.search(r'multiply connected \(shared edge\)',log,re.I)
            and bool(re.search(r'Number of regions:\s*1\s*\(OK\)',log)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--input-dir',type=Path,default=None)
    p.add_argument('--heading',type=int,choices=range(0,360,45),default=180)
    p.add_argument('--jobs',type=int,default=8);p.add_argument('--iterations',type=int,default=1500)
    p.add_argument('--mesh-only',action='store_true');p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();a.input_dir=(a.input_dir or a.root/'CFD/Step101_input').resolve();a.root=a.root.resolve()
    require(a.jobs>0 and a.iterations>=100,'Invalid solver settings')
    a.speed=20;a.ti=.05;a.length_scale=.1
    orig=load_original(a.input_dir)
    if not a.prepare_only:
        require('2412' in os.environ.get('WM_PROJECT_VERSION',''),'Source OpenFOAM v2412 first')
        cmds=['surfaceCheck','blockMesh','snappyHexMesh','checkMesh']
        if not a.mesh_only:cmds+=['simpleFoam']+(['mpirun','decomposePar','reconstructPar'] if a.jobs>1 else [])
        require(all(shutil.which(c) for c in cmds),'Missing OpenFOAM commands')
    out=a.root/'CFD'/('Step101_mesh_retry_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    results=[];selected=None
    print('OUTPUT:',out,flush=True)
    try:
        for trial in TRIALS:
            a.level=trial['level'];case=out/trial['name'];rec=dict(trial);results.append(rec)
            meta=orig.generate(case,a.input_dir,a,a.heading);configure(case,trial)
            meta['mesh_retry']=trial;orig.put(case/'case_metadata.json',json.dumps(meta,indent=2))
            if a.prepare_only:rec['status']='prepared_only';continue
            try:
                orig.run(case,['surfaceCheck','constant/triSurface/robot.stl'],'log.surfaceCheck')
                require('Surface is closed.' in (case/'log.surfaceCheck').read_text(),'Surface not reported closed')
                orig.run(case,['blockMesh'],'log.blockMesh')
                orig.run(case,['snappyHexMesh','-overwrite'],'log.snappyHexMesh')
                orig.run(case,['checkMesh','-allGeometry','-allTopology'],'log.checkMesh')
                log=(case/'log.checkMesh').read_text();require(mesh_pass(log),'Independent mesh gate failed')
            except RuntimeError as e:
                rec.update(status='rejected',reason=str(e));print('REJECTED:',case.name,e,flush=True);continue
            rec['status']='mesh_pass';selected=case.name;print('MESH PASSED:',case,flush=True)
            if not a.mesh_only:
                shutil.copytree(case/'0.orig',case/'0')
                if a.jobs>1:
                    orig.run(case,['decomposePar'],'log.decomposePar')
                    orig.run(case,['mpirun','-np',str(a.jobs),'simpleFoam','-parallel'],'log.simpleFoam')
                    orig.run(case,['reconstructPar','-latestTime'],'log.reconstructPar')
                else:orig.run(case,['simpleFoam'],'log.simpleFoam')
                orig.summarize(case,meta,a.input_dir);rec['status']='solver_completed'
            break
        if not a.prepare_only:require(selected is not None,'No candidate passed: do not solve; inspect review archive')
    finally:
        orig.put(out/'mesh_retry_report.json',json.dumps(dict(selected=selected,trials=results,prepare_only=a.prepare_only,mesh_only=a.mesh_only),indent=2))
        zpath=out/'Step101_mesh_retry_review.zip'
        with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
            for f in out.rglob('*'):
                if not f.is_file() or any(x.startswith('processor') for x in f.relative_to(out).parts):continue
                if f.name.startswith('log.') or f.name in ('case_metadata.json','mesh_retry_report.json','load_report.json','snappyHexMeshDict','blockMeshDict') or 'postProcessing' in f.parts:z.write(f,f.relative_to(out))
        print('REVIEW:',zpath,flush=True)
if __name__=='__main__':main()
