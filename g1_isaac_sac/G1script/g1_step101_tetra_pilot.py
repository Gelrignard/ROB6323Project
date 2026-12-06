#!/usr/bin/env python3
"""Independent Gmsh fixed-surface tetrahedral meshing pilot; never solves CFD."""
import argparse, datetime, hashlib, importlib.util, json, os, re, shutil, struct, subprocess, zipfile
from pathlib import Path

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def run(case,cmd,log,timeout):
    print('RUN:', ' '.join(map(str,cmd)),flush=True)
    with (case/log).open('w') as f:
        result=subprocess.run(cmd,cwd=case,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    require(result.returncode==0, f'{cmd[0]} returned {result.returncode}; inspect {case/log}')

def geo():
    # Use the original discrete STL boundary without ClassifySurfaces/CreateGeometry,
    # which would remesh it. The outer rectangular shell is native Gmsh geometry.
    s=['SetFactory("Built-in");','Merge "constant/triSurface/robot.stl";', 'robotSurfaces[] = Surface{:};', 'Mesh.MshFileVersion = 2.2;', 'Mesh.Binary = 0;', 'Mesh.Algorithm = 6;', 'Mesh.Algorithm3D = 1;', 'Mesh.Optimize = 1;', 'Mesh.MeshSizeFromPoints = 0;', 'Mesh.MeshSizeFromCurvature = 0;', 'Mesh.MeshSizeExtendFromBoundary = 0;', 'Mesh.MeshSizeMin = 0.004;', 'Mesh.MeshSizeMax = 0.25;']
    pts=[(-6,-4,-4),(12,-4,-4),(12,4,-4),(-6,4,-4),(-6,-4,5),(12,-4,5),(12,4,5),(-6,4,5)]
    for i,(x,y,z) in enumerate(pts,101): s.append(f'Point({i}) = {{{x},{y},{z},0.25}};')
    lines=[(1,2),(2,3),(3,4),(4,1),(5,6),(6,7),(7,8),(8,5),(1,5),(2,6),(3,7),(4,8)]
    for i,(a,b) in enumerate(lines,101):s.append(f'Line({i}) = {{{100+a},{100+b}}};')
    loops=[(-4,-3,-2,-1),(5,6,7,8),(9,-8,-12,4),(2,11,-6,-10),(1,10,-5,-9),(3,12,-7,-11)]
    for i,loop in enumerate(loops,201):
        ids=','.join(str((100+abs(l))*(1 if l>0 else -1)) for l in loop)
        s.extend([f'Curve Loop({i}) = {{{ids}}};',f'Plane Surface({i}) = {{{i}}};'])
    s.extend(['Surface Loop(301) = {201,202,203,204,205,206};','Surface Loop(302) = {robotSurfaces[]};','Volume(401) = {301,302};', 'Physical Surface("robot", 501) = {robotSurfaces[]};','Physical Surface("inlet", 502) = {203};','Physical Surface("outlet", 503) = {204};','Physical Surface("sides", 504) = {201,202,205,206};','Physical Volume("fluid", 505) = {401};', 'Field[1] = Box;', 'Field[1].VIn = 0.015625;', 'Field[1].VOut = 0.25;', 'Field[1].XMin = -0.45;', 'Field[1].XMax = 1.5;', 'Field[1].YMin = -0.55;', 'Field[1].YMax = 0.55;', 'Field[1].ZMin = -0.3;', 'Field[1].ZMax = 1.6;', 'Field[1].Thickness = 0.8;', 'Background Field = 1;'])
    return '\n'.join(s)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');p.add_argument('--jobs',type=int,default=8);p.add_argument('--timeout-min',type=float,default=30);p.add_argument('--prepare-only',action='store_true');a=p.parse_args();require(a.jobs>0 and a.timeout_min>0,'invalid jobs/timeout')
    inp=a.root/'CFD/Step101_input'; src=inp/'g1_step101_robot_cfd.py'; require(src.is_file(),'missing original Step101 generator')
    require(sha(src)=='654ac88720d49e4a1f8edf9f7ec07444f465e5bd035ad52a2530ae40f53412cf','original generator hash changed')
    if not a.prepare_only:
        require('2412' in os.environ.get('WM_PROJECT_VERSION',''),'source OpenFOAM v2412 bashrc first');require(all(shutil.which(x) for x in ['gmsh','gmshToFoam','surfaceCheck','checkMesh']),'missing gmsh or OpenFOAM utility')
    spec=importlib.util.spec_from_file_location('base',src);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    out=a.root/'CFD'/('Step101_tetra_pilot_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);case=out/'flow_to_180';report={'scope':'mesh only; no CFD solve','pass':False};print('OUTPUT:',out,flush=True)
    try:
        conf=argparse.Namespace(speed=20.,ti=.05,length_scale=.1,level=4,jobs=a.jobs,iterations=1500)
        meta=base.generate(case,inp,conf,180);stl=case/'constant/triSurface/robot.stl'; n=struct.unpack_from('<I',stl.read_bytes(),80)[0]
        report.update(surface_sha256=sha(stl),expected_robot_triangles=n,mesher='Gmsh fixed discrete STL surface; Delaunay tetrahedra',domain=meta['domain_m'])
        (case/'mesh.geo').write_text(geo());meta['mesh_method']=report['mesher'];meta['surface_nominal_cell_m']=None;meta['near_volume_target_m']=.015625;(case/'case_metadata.json').write_text(json.dumps(meta,indent=2))
        if a.prepare_only: report['status']='prepared_only';return
        timeout=a.timeout_min*60
        run(case,['surfaceCheck','constant/triSurface/robot.stl'],'log.surfaceCheck',timeout)
        run(case,['gmsh','mesh.geo','-3','-format','msh2','-o','fluid.msh','-nt',str(a.jobs)],'log.gmsh',timeout)
        require((case/'fluid.msh').is_file(),'Gmsh did not export fluid.msh')
        run(case,['gmshToFoam','fluid.msh'],'log.gmshToFoam',timeout)
        # Gmsh physical groups must preserve the complete original robot boundary.
        boundary=case/'constant/polyMesh/boundary';text=boundary.read_text();counts={}
        for name,body in re.findall(r'(?m)^\s*([A-Za-z_][\w]*)\s*\{([^{}]*)\}',text):
            nmatch=re.search(r'\bnFaces\s+(\d+)\s*;',body)
            if nmatch: counts[name]=int(nmatch.group(1))
        report['patch_face_counts']=counts
        require(all(counts.get(k,0)>0 for k in ('inlet','outlet','sides','robot')),'required patch missing or empty')
        require(all(k in ('inlet','outlet','sides','robot') or v==0 for k,v in counts.items()),'unexpected nonempty patch')
        # Face count is a necessary but not sufficient test of unchanged surface geometry.
        require(counts['robot']==n,'robot surface triangle count changed; reject fixed-surface pilot')
        for name,typ in [('robot','wall'),('sides','symmetry')]:
            pattern=rf'(?ms)(^\s*{name}\s*\{{[^{{}}]*?\btype\s+)\w+(\s*;)'
            text,k=re.subn(pattern,rf'\g<1>{typ}\g<2>',text);require(k==1,f'cannot set {name} patch type')
        boundary.write_text(text)
        # Preserve the same independent acceptance gate. No solver is ever invoked.
        run(case,['checkMesh','-constant','-allGeometry','-allTopology','-writeSets','vtk','-write-edges'],'log.checkMesh',timeout)
        log=(case/'log.checkMesh').read_text();edges=[int(x) for x in re.findall(r'Wrote\s+(\d+)\s+bad edges',log)];report['bad_edges']=max(edges,default=0)
        report['pass']=bool(re.search(r'^\s*Mesh OK\.?\s*$',log,re.M)) and report['bad_edges']==0 and 'multiply connected (shared edge)' not in log
        require(report['pass'],'Independent mesh quality gate failed; do not solve')
        report['status']='mesh_pass_no_solver'
    except Exception as e:
        report['status']='failed';report['error']=str(e);raise
    finally:
        (out/'tetra_report.json').write_text(json.dumps(report,indent=2));archive=out/'Step101_tetra_pilot_review.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in out.rglob('*'):
                if f.is_file() and (f.name.startswith('log.') or f.name in ('mesh.geo','case_metadata.json','tetra_report.json','boundary')):z.write(f,f.relative_to(out))
        print('REVIEW:',archive,flush=True)
if __name__=='__main__':main()
