#!/usr/bin/env python3
"""G1 Step99: obstacle-resolved steady RANS pilot. OpenCFD OpenFOAM v2312/v2412.
No robot dynamics changes. Export Cartesian cell-centered U,k,epsilon,p fields.
No synthetic field masquerading as CFD. Use an empty-domain baseline and refine.
"""
import argparse, hashlib, itertools, json, math, os, re, shutil, subprocess, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def put(p,s): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
def header(name,cls='dictionary'):
    return f'FoamFile\n{{\n version 2.0;\n format ascii;\n class {cls};\n object {name};\n}}\n'
def fmt(v): return '('+' '.join(f'{x:.12g}' for x in v)+')'
def course(origin,distance):
    x,y=origin;return [[x+.325*distance,y+.25,.32,.55,.9],[x+.675*distance,y-.25,.32,.55,.9]]
def mesh(case,origin,distance,boxes,h,heading):
    # Exact obstacle edges; same grid in empty and obstructed cases.
    ox,oy=origin; allboxes=course(origin,distance)
    X=sorted(set([ox-9,ox-2,ox+distance+2,ox+distance+9]+[b[0]+s*b[2] for b in allboxes for s in (-1,1)]))
    Y=sorted(set([oy-9,oy-2,oy+2,oy+9]+[b[1]+s*b[3] for b in allboxes for s in (-1,1)]))
    Z=[0,.9,2.,5.,12.]
    cuts=[np.array(v) for v in (X,Y,Z)]
    ns=[]
    for j,v in enumerate(cuts):
        n=[]
        for i,(a,b) in enumerate(zip(v[:-1],v[1:])):
            # Larger cells far from course; consistent subdivisions across blocks.
            d=h if (j==2 and i<2 or j<2 and 0<i<len(v)-2) else 3*h
            n.append(max(1,math.ceil((b-a)/d-1e-9)))
        ns.append(n)
    shape=tuple(len(v)-1 for v in cuts)
    fluid=set();solid=set()
    for ijk in itertools.product(*(range(n) for n in shape)):
        x,y,z=[(cuts[j][i]+cuts[j][i+1])/2 for j,i in enumerate(ijk)]
        (solid if any(abs(x-b[0])<b[2] and abs(y-b[1])<b[3] and z<b[4] for b in boxes) else fluid).add(ijk)
    # Only vertices used by fluid blocks, no orphan points.
    offs=[(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
    nodes=sorted({tuple(np.array(ijk)+off) for ijk in fluid for off in offs});idx={p:i for i,p in enumerate(nodes)}
    patches={k:[] for k in ('inlet','outlet','side_low','side_high','top','ground')};
    if boxes:patches['obstacles']=[]
    faces=[(0,-1,[0,4,7,3]),(0,1,[1,2,6,5]),(1,-1,[0,1,5,4]),(1,1,[3,7,6,2]),(2,-1,[0,3,2,1]),(2,1,[4,5,6,7])]
    direction={0:(1,0),90:(0,1),180:(-1,0),270:(0,-1)}[heading]
    block=[];count=0;vol=0.;area={k:0. for k in patches}
    for ijk in sorted(fluid):
        v=[idx[tuple(np.array(ijk)+off)] for off in offs];n=[ns[j][i] for j,i in enumerate(ijk)];ds=[cuts[j][i+1]-cuts[j][i] for j,i in enumerate(ijk)];count+=math.prod(n);vol+=math.prod(ds)
        block.append(f'hex ({" ".join(map(str,v))}) ({" ".join(map(str,n))}) simpleGrading (1 1 1)')
        for j,s,f in faces:
            near=list(ijk);near[j]+=s;near=tuple(near)
            if near in fluid:continue
            if near in solid:k='obstacles'
            elif j==2:k='ground' if s<0 else 'top'
            else:k=('side_low' if s<0 else 'side_high') if direction[j]==0 else ('inlet' if direction[j]*s<0 else 'outlet')
            patches[k].append('('+' '.join(str(v[q]) for q in f)+')');area[k]+=math.prod(ds[l] for l in range(3) if l!=j)
    expected=math.prod(v[-1]-v[0] for v in cuts)-sum(4*b[2]*b[3]*b[4] for b in boxes)
    need(abs(vol-expected)<1e-7,'mesh volume mismatch')
    need(abs(area['inlet']-area['outlet'])<1e-8,'in/out area mismatch')
    if boxes:need(abs(area['obstacles']-sum(4*b[2]*b[3]+4*(b[2]+b[3])*b[4] for b in boxes))<1e-7,'obstacle wall area mismatch')
    vert='\n'.join(fmt([cuts[j][i] for j,i in enumerate(p)]) for p in nodes)
    boundary='\n'.join(f'{k} {{ type {"wall" if k in ("ground","obstacles") else "symmetryPlane" if k in ("top","side_low","side_high") else "patch"}; faces (\n'+ '\n'.join(f)+ '\n); }' for k,f in patches.items())
    put(case/'system/blockMeshDict',header('blockMeshDict')+f'convertToMeters 1;\nvertices (\n{vert}\n);\nblocks (\n'+ '\n'.join(block)+f'\n);\nedges ();\nboundary (\n{boundary}\n);\nmergePatchPairs ();\n')
    edges=[np.concatenate([np.linspace(v[i],v[i+1],n+1)[:-1] for i,n in enumerate(ns[j])]+[v[-1:]]) for j,v in enumerate(cuts)]
    return dict(cells=count,fluid_volume_m3=vol,patch_area_m2=area,edges=[v.tolist() for v in edges],heading_deg=heading,boxes=boxes,origin=list(origin),distance_m=distance,nominal_near_mesh_m=h)

def casefiles(case,m,U,z0,iterations,jobs):
    d={0:(1,0,0),90:(0,1,0),180:(-1,0,0),270:(0,-1,0)}[m['heading_deg']];us=.41*U/math.log((10+z0)/z0);k=us**2/math.sqrt(.09);ep=us**3/(.41*(1+z0));vec=fmt(np.array(d)*U)
    abl=f'flowDir {fmt(d)}; zDir (0 0 1); Uref {U}; Zref 10; z0 uniform {z0}; d uniform 0;'
    fields={
        'U':('[0 1 -1 0 0 0 0]',vec,f'type atmBoundaryLayerInletVelocity; {abl} value uniform {vec};','type pressureInletOutletVelocity; value uniform (0 0 0);','type noSlip;','type noSlip;'),
        'p':('[0 2 -2 0 0 0 0]','0','type zeroGradient;','type fixedValue; value uniform 0;','type zeroGradient;','type zeroGradient;'),
        'k':('[0 2 -2 0 0 0 0]',str(k),f'type atmBoundaryLayerInletK; {abl} value uniform {k};',f'type inletOutlet; inletValue uniform {k}; value uniform {k};',f'type kqRWallFunction; value uniform {k};',f'type kqRWallFunction; value uniform {k};'),
        'epsilon':('[0 2 -3 0 0 0 0]',str(ep),f'type atmBoundaryLayerInletEpsilon; {abl} value uniform {ep};',f'type inletOutlet; inletValue uniform {ep}; value uniform {ep};',f'type atmEpsilonWallFunction; z0 uniform {z0}; value uniform {ep};',f'type epsilonWallFunction; value uniform {ep};'),
        'nut':('[0 2 -1 0 0 0 0]','0','type calculated; value uniform 0;','type calculated; value uniform 0;',f'type atmNutkWallFunction; z0 uniform {z0}; value uniform 0;','type nutkWallFunction; value uniform 0;')}
    for name,(dim,init,inlet,outlet,ground,wall) in fields.items():
        b={'inlet':inlet,'outlet':outlet,'ground':ground,'top':'type symmetryPlane;','side_low':'type symmetryPlane;','side_high':'type symmetryPlane;'}
        if m['boxes']:b['obstacles']=wall
        bc='\n'.join(f'{key} {{ {value} }}' for key,value in b.items())
        put(case/'0'/name,header(name,'volVectorField' if name=='U' else 'volScalarField')+f'dimensions {dim};\ninternalField uniform {init};\nboundaryField {{\n{bc}\n}}\n')
    put(case/'constant/transportProperties',header('transportProperties')+'transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] 1.5e-5;\n')
    put(case/'constant/turbulenceProperties',header('turbulenceProperties')+'simulationType RAS;\nRAS { RASModel kEpsilon; turbulence on; printCoeffs on; }\n')
    flux='\n'.join(f'flux_{p} {{ type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name {p}; operation sum; fields (phi); writeFields false; writeControl timeStep; writeInterval 1; log false; }}' for p in ('inlet','outlet'))
    put(case/'system/controlDict',header('controlDict')+f'''application simpleFoam;
libs ("libatmosphericModels.so");
startFrom startTime; startTime 0; stopAt endTime; endTime {iterations}; deltaT 1;
writeControl timeStep; writeInterval 100; purgeWrite 2;
writeFormat ascii; writePrecision 10; writeCompression off; timeFormat general; timePrecision 8; runTimeModifiable false;
functions {{ {flux} }}
''')
    put(case/'system/fvSchemes',header('fvSchemes')+'''ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind; div(phi,epsilon) bounded Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
''')
    put(case/'system/fvSolution',header('fvSolution')+'''solvers {
 p { solver GAMG; tolerance 1e-8; relTol 0.05; smoother GaussSeidel; }
 "(U|k|epsilon)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; residualControl { p 1e-5; U 1e-5; k 1e-5; epsilon 1e-5; } }
relaxationFactors { fields { p 0.3; } equations { U 0.7; k 0.5; epsilon 0.5; } }
''')
    put(case/'system/decomposeParDict',header('decomposeParDict')+f'numberOfSubdomains {jobs};\nmethod scotch;\n')
    m.update(reference_speed_mps=U,reference_height_m=10,roughness_m=z0,model='steady incompressible k-epsilon RANS, neutral log ABL',openfoam_version=os.environ.get('WM_PROJECT_VERSION','not loaded'),iterations=iterations,jobs=jobs)
    put(case/'case_metadata.json',json.dumps(m,indent=2));put(case/'case.foam','')

def run(case,cmd,log):
    print('RUN',case.name,*cmd,flush=True)
    with (case/log).open('w') as f:
        p=subprocess.Popen(cmd,cwd=case,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:
            f.write(line);f.flush()
            if line.startswith(('Time =','Mesh OK','SIMPLE solution converged','--> FOAM FATAL','End')):print(line.rstrip(),flush=True)
        code=p.wait()
    need(code==0,f'{cmd[0]} exit {code}: {case/log}')

def read_field(p,n,components):
    s=re.sub(r'/\*.*?\*/|//[^\n]*','',p.read_text(),flags=re.S)
    m=re.search(r'internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;',s,re.S)
    if m:
        need(int(m[1])==n,f'{p}: wrong length');a=np.fromstring(m[2].replace('(',' ').replace(')',' '),sep=' ')
        need(a.size==n*components,f'{p}: wrong components');return a.reshape(n,components)
    m=re.search(r'internalField\s+uniform\s+([^;]+);',s);need(m is not None,f'{p}: unknown ASCII internal field');a=np.fromstring(m[1].replace('(',' ').replace(')',' '),sep=' ');need(a.size==components,str(p));return np.tile(a,(n,1))

def grid_fields(m,C,vals):
    edges=[np.asarray(e) for e in m['edges']];axes=[(e[:-1]+e[1:])/2 for e in edges];shape=tuple(len(a) for a in axes)
    inds=tuple(np.searchsorted(e,C[:,j],side='right')-1 for j,e in enumerate(edges));need(all(np.all((i>=0)&(i<len(a))) for i,a in zip(inds,axes)),'centre outside grid')
    need(max(np.abs(axes[j][inds[j]]-C[:,j]).max() for j in range(3))<1e-6,'non-Cartesian centres');need(len(np.unique(np.ravel_multi_index(inds,shape)))==len(C),'duplicate cell')
    mask=np.zeros(shape,bool);mask[inds]=True;X,Y,Z=np.meshgrid(*axes,indexing='ij');expected=np.ones(shape,bool)
    for x,y,hx,hy,hz in m['boxes']:expected &= ~((abs(X-x)<hx)&(abs(Y-y)<hy)&(Z<hz))
    need(np.array_equal(mask,expected),'fluid/solid mask mismatch')
    out={};
    for name,v in vals.items():
        need(np.isfinite(v).all(),f'nonfinite {name}');g=np.full(shape+(v.shape[1],),np.nan,np.float32);g[inds]=v;out[name]=g if v.shape[1]>1 else g[...,0]
    return axes,mask,out

def sample_field(path,points):
    """Strict trilinear interpolation. NaN stencil or out-of-grid -> explicit failure.
    Returns U in m/s already at local height; do not apply wind shear again.
    """
    from scipy.interpolate import RegularGridInterpolator
    with np.load(path,allow_pickle=False) as z:
        q=RegularGridInterpolator((z['x'],z['y'],z['z']),z['U'],bounds_error=True)(np.atleast_2d(points))
    need(np.isfinite(q).all(),'query intersects solid stencil; refine or use wall-aware interpolation');return q

def last_flux(case,name):
    paths=list((case/'postProcessing'/('flux_'+name)).glob('*/surfaceFieldValue.dat'));need(paths,'missing flux '+name)
    rows=[]
    for p in paths:
        for line in p.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith('#'):rows.append(tuple(map(float,line.split())))
    need(rows,'empty flux');return max(rows,key=lambda r:r[0])

def export(case):
    m=json.loads((case/'case_metadata.json').read_text());n=m['cells'];times=[]
    for p in case.iterdir():
        try:t=float(p.name)
        except ValueError:continue
        if p.is_dir() and t>0 and (p/'U').is_file():times.append((t,p))
    need(times,'no solved time');t,p=max(times);C=read_field(p/'C',n,3);vals={v:read_field(p/v,n,3 if v=='U' else 1) for v in ('U','p','k','epsilon')};need((vals['k']>=0).all() and (vals['epsilon']>0).all(),'unphysical turbulence values')
    axes,mask,g=grid_fields(m,C,vals);np.savez_compressed(case/'mean_flow.npz',x=axes[0],y=axes[1],z=axes[2],fluid=mask,**g)
    i,o=last_flux(case,'inlet'),last_flux(case,'outlet');need(i[0]==o[0]==t,'flux time not equal to exported solution');imb=abs(i[1]+o[1])/max(abs(i[1]),1e-12)
    log=(case/'log.simpleFoam').read_text();rs={}
    for name,v in re.findall(r'Solving for (\w+), Initial residual = ([\d.eE+-]+)',log):rs[name]=float(v)
    converged='SIMPLE solution converged' in log;gate=bool(converged and imb<.001 and i[1]<0<o[1])
    report=dict(**m,solved_iteration=t,solver_reported_converged=converged,flux_in_m3_s=i[1],flux_out_m3_s=o[1],relative_flux_imbalance=imb,last_initial_residuals=rs,preliminary_numerical_gate=gate,peak_local_speed_mps=float(np.linalg.norm(vals['U'],axis=1).max()),flow_sha256=hashlib.sha256((case/'mean_flow.npz').read_bytes()).hexdigest(),note='Mean RANS field only; no LES, calibration, or mesh-independence claim. Do not replay as reference wind without changing shear handling.')
    put(case/'field_report.json',json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ('solved_iteration','solver_reported_converged','relative_flux_imbalance','preliminary_numerical_gate','peak_local_speed_mps')},indent=2),flush=True)
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        j=int(np.argmin(abs(axes[2]-.77)));fig,ax=plt.subplots(figsize=(12,6));u=g['U'][:,:,j,:];speed=np.linalg.norm(u,axis=-1);im=ax.pcolormesh(axes[0],axes[1],speed.T,shading='nearest');fig.colorbar(im,ax=ax,label='Mean local speed (m/s)');xx,yy=np.meshgrid(axes[0],axes[1],indexing='ij');s=(slice(None,None,4),slice(None,None,4));ax.quiver(xx[s],yy[s],u[s+(0,)],u[s+(1,)],color='white',alpha=.7);ax.set(xlabel='World x (m)',ylabel='World y (m)',title=f'RANS mean flow at z={axes[2][j]:.3f} m; heading {m["heading_deg"]}°');ax.set_aspect('equal');fig.tight_layout();fig.savefig(case/'pelvis_flow.png',dpi=160);plt.close(fig)
    except ImportError:print('matplotlib missing; no plot')
    return report

def solve(case,jobs):
    run(case,['blockMesh'],'log.blockMesh');run(case,['checkMesh','-allGeometry','-allTopology'],'log.checkMesh');need('Mesh OK' in (case/'log.checkMesh').read_text(),'checkMesh did not report Mesh OK')
    if jobs>1:
        run(case,['decomposePar'],'log.decomposePar');run(case,['mpirun','-np',str(jobs),'simpleFoam','-parallel'],'log.simpleFoam');run(case,['reconstructPar','-latestTime'],'log.reconstructPar')
    else:run(case,['simpleFoam'],'log.simpleFoam')
    run(case,['postProcess','-func','writeCellCentres','-latestTime'],'log.cellCentres');return export(case)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');p.add_argument('--prepared',type=Path);p.add_argument('--out',type=Path);p.add_argument('--heading',type=int,nargs='+',choices=(0,90,180,270),default=[0]);p.add_argument('--speed',type=float,default=25);p.add_argument('--roughness',type=float,default=.03);p.add_argument('--distance',type=float,default=8);p.add_argument('--mesh',type=float,default=.15);p.add_argument('--jobs',type=int,default=8);p.add_argument('--iterations',type=int,default=1500);p.add_argument('--generate-only',action='store_true');p.add_argument('--obstacles-only',action='store_true');a=p.parse_args()
    need(0<a.speed<=70 and .001<=a.roughness<=.1 and 4<=a.distance<=12 and .05<=a.mesh<=.4 and 1<=a.jobs<=32 and a.iterations>=100,'bad settings')
    if not a.generate_only:
        need(os.environ.get('WM_PROJECT_VERSION','').lstrip('v') in ('2312','2412'),'Source OpenCFD OpenFOAM v2312 or v2412 bashrc first')
        for exe in ['blockMesh','checkMesh','simpleFoam','postProcess']+(['mpirun','decomposePar','reconstructPar'] if a.jobs>1 else []):need(shutil.which(exe),'Missing '+exe)
    prep=a.prepared
    if prep is None:
        ps=sorted(q for q in (a.root/'Sim2Sim').glob('Step96A_*') if (q/'isaac_contract.json').is_file());need(ps,'No Step96A contract');prep=ps[-1]
    c=json.loads((prep/'isaac_contract.json').read_text());origin=c['init_state']['pos'][:2]
    out=a.out or a.root/'CFD'/('Step99_RANS_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out=out.resolve();out.mkdir(parents=True,exist_ok=False);reports=[]
    try:
        for heading in a.heading:
            for enabled in ([True] if a.obstacles_only else [False,True]):
                case=out/f'{heading}deg_{"obstacles" if enabled else "empty"}';m=mesh(case,origin,a.distance,course(origin,a.distance) if enabled else [],a.mesh,heading);casefiles(case,m,a.speed,a.roughness,a.iterations,a.jobs);print(case,'cells',m['cells'],flush=True)
                if not a.generate_only:reports.append(solve(case,a.jobs))
        if reports:
            # Compare empty-course profile with intended neutral inlet profile along route.
            for r in reports:
                if not r['boxes']:
                    path=out/f'{r["heading_deg"]}deg_empty/mean_flow.npz';pts=np.array([[origin[0]+x,origin[1],z] for x in np.linspace(0,a.distance,9) for z in (.3,.77,1.2,1.5)])
                    v=sample_field(path,pts);ref=a.speed*np.log((pts[:,2]+a.roughness)/a.roughness)/math.log((10+a.roughness)/a.roughness);r['empty_course_profile_relative_rmse']=float(np.sqrt(np.mean(((np.linalg.norm(v,axis=1)-ref)/ref)**2)))
            put(out/'summary.json',json.dumps(reports,indent=2))
    finally:
        with zipfile.ZipFile(out/'Step99_review.zip','w',zipfile.ZIP_DEFLATED) as z:
            for file in out.rglob('*'):
                if file.is_file() and (file.name in ('case_metadata.json','field_report.json','summary.json','pelvis_flow.png') or file.name.startswith('log.')) and not any(part.startswith('processor') for part in file.relative_to(out).parts):z.write(file,file.relative_to(out))
        print("Review and output:",out,flush=True)
    print('Output:',out,flush=True)
if __name__=='__main__':main()
