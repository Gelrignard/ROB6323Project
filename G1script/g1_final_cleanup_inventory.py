#!/usr/bin/env python3
"""Read-only multi-folder inventory for the final G1 research cleanup."""
import argparse, collections, csv, hashlib, json, os, re, shutil, stat, subprocess, time, zipfile
from pathlib import Path

PINNED = {
 'runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt': 'Step 81 / Step 87 parent',
 'runs/pure_sac/wind/20261203_142615_574867/sac_4096.pt': 'Step 76 parent',
 'runs/pure_sac/wind/20261129_123834_139393/sac_11500.pt': 'Original SAC / evaluator scoring baseline',
 'Shielding eval/Step82_validation_20261203_175633/82B_OU_holdout/result.npz': 'Step 83 reference raw evidence',
 'Shielding eval/g1_mesh_audit_20261130_113428_339661.zip': 'Aerodynamic mesh audit input',
 'Shielding eval/g1_adaptive_gpu_wake.npz': 'Wake model input',
 'Shielding eval/g1_adaptive_gpu_wake.json': 'Wake model input',
 'Shielding eval/g1_adaptive_surface_gpu.npz': 'Adaptive surface model input',
 'Shielding eval/g1_adaptive_surface_gpu.json': 'Adaptive surface model input',
}
VIDEOS={'.mp4','.avi','.mov','.mkv','.webm','.m4v','.gif'}
MODELS={'.pt','.pth','.ckpt','.onnx','.safetensors','.jit','.pkl','.pickle','.h5','.tflite'}
RAW={'.npz','.npy','.parquet','.hdf5','.h5','.bag','.db3','.mcap','.bin'}
ARCHIVES={'.zip','.tar','.gz','.tgz','.7z','.xz','.bz2','.zst'}
TEXT={'.csv','.json','.jsonl','.yaml','.yml','.toml','.ini','.cfg','.txt','.md','.log','.tsv','.xml','.py','.sh','.ipynb','.rst'}
ASSETS={'.usd','.usda','.usdc','.usdz','.urdf','.mjcf','.stl','.obj','.dae','.ply','.mesh','.mtl','.png','.jpg','.jpeg','.svg','.pdf','.docx','.pptx'}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def scan(root):
    rows=[];errors=[]
    for directory, dirs, files in os.walk(root,followlinks=False,onerror=lambda e:errors.append(str(e))):
        d=Path(directory)
        for name in sorted(list(dirs)+files):
            p=d/name
            try:
                s=p.lstat(); mode=s.st_mode
                if stat.S_ISDIR(mode): continue
                kind='symlink' if stat.S_ISLNK(mode) else 'file' if stat.S_ISREG(mode) else 'special'
                rows.append(dict(path=p.relative_to(root).as_posix(),size_bytes=s.st_size,allocated_bytes=getattr(s,'st_blocks',0)*512,mtime_ns=s.st_mtime_ns,kind=kind,extension=p.suffix.lower(),hardlinks=s.st_nlink,inode=f'{s.st_dev}:{s.st_ino}',sha256='',duplicate_group='',category='',recommendation='',reason=''))
            except OSError as e: errors.append(f'{p}: {e}')
        dirs[:]=[x for x in dirs if not (d/x).is_symlink()]
    return sorted(rows,key=lambda r:r['path']),errors

def classify(row,latest):
    p=Path(row['path']); e=row['extension']; n=p.name.lower(); parts=set(p.parts)
    if row['kind']!='file': return 'special','KEEP','Symlink or nonregular entry; not followed'
    if row['path'] in PINNED: return 'dependency','KEEP',PINNED[row['path']]
    if '.git' in parts or '.venv' in parts: return 'repository_or_environment','KEEP','Do not alter repository or environment'
    if e in TEXT: return 'records_and_source','KEEP','Preserve scripts, CSV, JSON, configuration and logs'
    if '__pycache__' in parts or e in {'.pyc','.pyo'}: return 'cache','REVIEW_CACHE','Rebuildable Python cache; no deletion performed'
    if e in VIDEOS: return 'video','REVIEW_VIDEO','Keep representative milestones; inspect video before selection'
    if e in MODELS:
        if row['path'] in latest: return 'checkpoint','KEEP','Highest numbered checkpoint within its run and prefix'
        return 'checkpoint','REVIEW_CHECKPOINT','Keep until milestone, dependencies and resume value verified'
    if e in RAW: return 'raw_evidence','REVIEW_ARCHIVE','Raw evidence or model fixture; verify dependencies and backup before moving'
    if e in ARCHIVES: return 'archive','REVIEW_ARCHIVE','Inspect archive contents and dependencies before moving'
    if e in ASSETS: return 'assets_and_documents','KEEP','Robot asset, image or research document'
    return 'other','KEEP','Unknown file type; conservative retention'

def csvwrite(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


# Hashes from archived evaluator and checkpoint metadata. A mismatch is a review
# item, not permission to replace a file or change the simulator.
EXPECTED_HASHES = {'project': {'evaluate_sac.py': 'c40e039e6eb4a28cd8ae52775d3cc10ac969c118bb7c053eafb9176864b73342', 'g1_wind_sac_14/__init__.py': '534a4935d670ba5bd9a2a159a575c8977d9e846ca4faba3d8ab93b542c6d60cf', 'g1_wind_sac_14/aerodynamics.py': '42eeb891031a1a4b06e91fa287dd9d8265d784be4bc5f056ff824c1d494a57b0', 'g1_wind_sac_14/audit.py': '2e1cfef3fac4bb6ac1c218d767539e6abf6d6276549dfbe160e66684ae287fb6', 'g1_wind_sac_14/cfg.py': 'b754ad1dc650aaa59628904ad918035db0b6a0c56984dd51c9079c6088038b60', 'g1_wind_sac_14/env.py': '26849446f92c47dcb70546dea69576cde0adcd0b1ec718c70b2dfdfcf122b41b', 'g1_wind_sac_14/history.py': '2f193218182ba50e00f577c938b54e1c78e24fe54fa7f18b2aa7463c9e42ed9f', 'g1_wind_sac_14/leg_collision.py': 'b7d031a5b53f519a4cad2eb350e1865d4b4962e2018e25a2e22981b96c98f20d', 'g1_wind_sac_14/locomotion.py': '5af47f941f81d6083929440f96bb313461f23daff787eda5a365a22e37c7e9dc', 'g1_wind_sac_14/recording.py': 'da040ce6239d976116526dca210fed0f1f24c04d63b81ffd1c333d98deda48f3', 'g1_wind_sac_14/robot_contract.py': '972ecac8384face5136a2e7eef2bfd1e2c6746b1d7f84f5771ea2a1a7ad403db', 'g1_wind_sac_14/sac.py': '108640b6d66f8efd8c911785e1c347f56bfa2e17cbe5f97f00513e412fe7eb79', 'g1_wind_sac_14/schedules.py': '265d8f8e96ecf2b60dfe9946d7f12f680336c1cf1b89e5b6821d88d4c79c375f', 'g1_wind_sac_14/storms.py': 'ffa309a4d590d5afd4d84e6a00f6ac10a1266c826ffd67048d422b8104b94f55', 'g1_wind_sac_14/usd_leg_collision.py': 'dffaff284b32106db4e8018793f52453822469bdaae528a43eab68cd93c18b15', 'g1_wind_sac_14/wind_math.py': '8dfd4c540b79bd61fc709c868b10830d4cc320f4e0dde41fea30962836ba3af3', 'train_sac.py': 'c1978daf5e31b2dbddd4ffc24c28182ec744032ef47b63f63fa8239fa606671c', 'runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt': '42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5', 'runs/pure_sac/wind/20261204_082853_164960/sac_8192.pt': '70c3d1516ed54b1768b0639bee7315495d3ab8bddf6e29d0c71aea20addbaa34', 'runs/pure_sac/wind/20261203_142615_574867/sac_4096.pt': '120a51bc749b0fc5c0ae481ed69a43c60fa07ce2bbb985c069814bc75461f840', 'runs/pure_sac/wind/20261129_123834_139393/sac_11500.pt': '2485d701dafbcc6a1963ce0ffbfd505e0f890d0539095d73ae8502020d6a359c', 'Shielding eval/g1_mesh_audit_20261130_113428_339661.zip': 'acb7f94bc776e93a7a28758593b56e61f9d955457726b906d906e88dcfb51c24', 'Shielding eval/g1_adaptive_gpu_wake.json': 'c2672b91ffa6bce6a7d50e45ae2c2389b5582b05800fdb8de3c77a8dfb2004ef', 'Shielding eval/g1_adaptive_gpu_wake.npz': 'e5e4fb02170f86cacee9f1217c175d96073dbef3d3c854f1c40505146f4ae9ec', 'Shielding eval/g1_adaptive_surface_gpu.json': 'd7adaf0b526858300a35cac34555ce8f2fb87ba590da38457f4e4c70b1d1d5ba', 'Shielding eval/g1_adaptive_surface_gpu.npz': '684963d91afded51e05d98a4f6d24eafed54a0e5ccef986e09b477b42770e625', 'runs/pure_sac/wind/20261204_125850_620039/sac_8192.pt': 'c6102a6461eded21625aaa3c15323b1493f917264f7bee59cd371d09ebf35c2a', 'runs/pure_sac/wind/20261204_140708_743898/sac_8192.pt': '942ce9689531846d52faed0811767637116abf14e7fb2d1ab4d8332002c0c4a3'}, 'scripts': {'g1_step79_pi_authority.py': '159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49', 'audit_g1_dynamic_wake_v2.py': '92d1e3a9bd46fb98782249cd58d82c5b5a6aea5f1c66640487e1ce139376cf3b', 'g1_wake_gpu_fixture.npz': '44db8c2981bf2780e058a96df69644d512c6b3f2b63a1bd2c1d53c015802a8cf', 'evaluate_g1_wake_pi.py': 'd5afe48187c7d77ff6d70bc34822f76484a0cd212514718ab2c1b1140d8139e7', 'g1_adaptive_gpu_wake.py': '14bc0a4fb801aa5afae2d938216f50facc768b665cf3fbd01b62f4e9ce6da287', 'g1_gpu_surface_fp32_pilot.py': 'af31b33d0224f64bbe3ee924f32f5726a9b12603ab149f7de1813e369441f477', 'g1_local_flow_ray_stratified.py': '8cc0f768f819877ca2e75b9e00b2762b16e51b8098b8a72979ff09ce805e29d2', 'g1_reduced_surface_audit.py': '79505e5dcc33cee4842f2149a600f9944a45c2317624a52104125d8b910ae568', 'g1_paired_surface_holdout.py': 'e29b299d769da5d2f200c2680e14aa3328803acda92cb416f0313b64fb49f762'}, 'home_evidence': {'g1_physical_aero_audit.zip': '99c9dba50927e7c5808f4175ee2a257f6369db5460235a41ac311b6e7753b361'}}

def single_file(root,p):
    s=p.lstat(); kind='symlink' if stat.S_ISLNK(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode) else 'special'
    return dict(path=p.relative_to(root).as_posix(),size_bytes=s.st_size,allocated_bytes=getattr(s,'st_blocks',0)*512,mtime_ns=s.st_mtime_ns,kind=kind,extension=p.suffix.lower(),hardlinks=s.st_nlink,inode=f'{s.st_dev}:{s.st_ino}',sha256='',duplicate_group='',category='',recommendation='',reason='')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    ap.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    ap.add_argument('--downloads',type=Path,default=Path.home()/'Downloads')
    ap.add_argument('--output',type=Path,default=Path.home()/'Downloads')
    ap.add_argument('--extra-root',type=Path,action='append',default=[],help='Additional G1 research directory only; repeat if needed')
    ap.add_argument('--skip-hashes',action='store_true',help='Skip duplicate hashing (pinned inputs are still checked)')
    a=ap.parse_args(); home=Path.home().resolve(); root=a.root.resolve(); scripts=a.scripts.resolve(); downloads=a.downloads.resolve(); dest=a.output.resolve()
    if not root.is_dir() or root in (Path('/'),home,home/'isaac',downloads) or not scripts.is_dir():ap.error('Provide the specific G1 project and G1script directories')
    roots={'project':root,'scripts':scripts}
    for p in sorted(root.parent.glob(root.name+'_archive*')):
        if p.is_dir() and not p.is_symlink():roots['archive_'+str(len(roots))]=p.resolve()
    for p in a.extra_root:
        p=p.resolve()
        if not p.is_dir() or p in (Path('/'),home,home/'isaac',downloads,home/'isaac/IsaacLab'):ap.error('Extra roots must be specific research directories')
        roots['extra_'+str(len(roots))]=p
    for label,p in roots.items():
        if dest==p or p in dest.parents:ap.error('Output must be outside scanned research directories')
        for label2,p2 in roots.items():
            if label!=label2 and (p==p2 or p in p2.parents):ap.error('Scanned directories overlap')
    rows=[];errors=[];locations=dict(roots,downloads_files=downloads,home_evidence=home)
    for label,p in roots.items():
        print('Scanning',label,p,flush=True); group,errs=scan(p);errors.extend(errs)
        for r in group:r['scope']=label; rows.append(r)
    # Only top-level filenames with explicit G1 prefixes; never scan all Downloads or home.
    for label,p,names in [('downloads_files',downloads,None),('home_evidence',home,['g1_physical_aero_audit.zip'])]:
        if not p.is_dir():continue
        for f in sorted(p.iterdir()):
            if f.is_dir() and not f.is_symlink():continue
            if names is not None and f.name not in names:continue
            if names is None and not re.match(r'^(g1[_ -]|run_g1_|audit_g1_|patch_g1_|evaluate_g1_)',f.name,re.I):continue
            try:r=single_file(p,f);r['scope']=label;rows.append(r)
            except OSError as e:errors.append(str(e))
    lookup={(r['scope'],r['path']):r for r in rows}
    latest=collections.defaultdict(list)
    for r in rows:
        p=Path(r['path']);m=re.fullmatch(r'(.*?)[_-](\d+)',p.stem)
        if r['kind']=='file' and r['extension'] in MODELS and m:latest[(r['scope'],str(p.parent),m[1],p.suffix)].append((int(m[2]),r['path']))
    latest_by_scope=collections.defaultdict(set)
    for key,v in latest.items():latest_by_scope[key[0]].add(max(v)[1])
    for r in rows:
        scope=r['scope']; p=Path(r['path']); r['category'],r['recommendation'],r['reason']=classify(r,latest_by_scope[scope]);r['absolute_path']=str(locations[scope]/p)
        if scope.startswith('archive_'):r['recommendation']='KEEP_ARCHIVED';r['reason']='Existing archive; preserve original paths and restoration journal'
        elif scope=='scripts' and r['extension'] not in VIDEOS|MODELS|ARCHIVES:r['recommendation']='KEEP';r['reason']='Script directory: source, configurations, fixtures and dependencies protected'
        if scope=='project' and p.parts and p.parts[0]=='Presentation_videos':r['recommendation']='KEEP_PRESENTATION';r['reason']='Presentation candidate; review visuals before any archival'
        if scope=='project' and ('robot_assets' in p.parts or '.git' in p.parts or '.venv' in p.parts):r['recommendation']='KEEP';r['reason']='Robot assets or repository/environment; do not modify'
        if r['path'] in EXPECTED_HASHES.get(scope,{}):r['recommendation']='KEEP_PINNED';r['reason']='Recorded checkpoint or final evaluator dependency'
    def checked_hash(r):
        p=Path(r['absolute_path']);s=p.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_size!=r['size_bytes'] or s.st_mtime_ns!=r['mtime_ns'] or f'{s.st_dev}:{s.st_ino}'!=r['inode']:raise OSError('File changed since scan')
        h=digest(p);t=p.lstat()
        if (s.st_ino,s.st_dev,s.st_size,s.st_mtime_ns)!=(t.st_ino,t.st_dev,t.st_size,t.st_mtime_ns):raise OSError('File changed during hash')
        r['sha256']=h;return h
    pins=[]
    for scope,entries in EXPECTED_HASHES.items():
        for rel,expected in entries.items():
            r=lookup.get((scope,rel));actual=''; status='missing'
            if r:
                try:actual=checked_hash(r);status='match' if actual==expected else 'MISMATCH'
                except OSError as e:status='unreadable';errors.append(f'{scope}/{rel}: {e}')
            pins.append(dict(scope=scope,path=rel,expected_sha256=expected,actual_sha256=actual,status=status))
    if not a.skip_hashes:
        bysize=collections.defaultdict(list)
        for r in rows:
            if r['kind']=='file' and r['size_bytes']>0 and not {'.git','.venv','robot_assets'}.intersection(Path(r['path']).parts) and r['extension'] in VIDEOS|MODELS|RAW|ARCHIVES|TEXT|{'.docx','.pdf','.pptx'}:bysize[r['size_bytes']].append(r)
        i=0
        print('Checking cross-folder duplicate candidates',flush=True)
        for size,grp in sorted(bysize.items(),reverse=True):
            if len(grp)<2:continue
            byhash=collections.defaultdict(list)
            for r in grp:
                try:byhash[r['sha256'] or checked_hash(r)].append(r)
                except OSError as e:errors.append(f'{r["absolute_path"]}: {e}')
            for h,group in byhash.items():
                if len(group)<2:continue
                i+=1
                for r in group:r['duplicate_group']=f'D{i:06d}'
    # Report filename references from script/config files, not file contents.
    binary=collections.defaultdict(list)
    for r in rows:
        if r['kind']=='file' and r['extension'] in MODELS|RAW|ARCHIVES:binary[Path(r['path']).name].append(r)
    refs=[]
    if binary:
        pattern=re.compile(r'(?<![\w.-])(?:'+'|'.join(re.escape(x) for x in sorted(binary,key=len,reverse=True))+r')(?![\w.-])')
        for r in rows:
            if r['scope'] not in ('scripts','project') or r['kind']!='file' or r['extension'] not in {'.py','.sh','.toml','.yaml','.yml'} or r['size_bytes']>4*1024*1024 or {'.git','.venv','robot_assets'}.intersection(Path(r['path']).parts):continue
            try:
                for name in set(pattern.findall(Path(r['absolute_path']).read_text(encoding='utf-8',errors='replace'))):
                    for b in binary[name]:refs.append(dict(scope=b['scope'],path=b['path'],reference_scope=r['scope'],reference_path=r['path']))
            except OSError as e:errors.append(str(e))
    rows.sort(key=lambda r:(r['scope'],r['path'])); fields=['scope','path','absolute_path','size_bytes','allocated_bytes','mtime_ns','kind','extension','hardlinks','inode','sha256','duplicate_group','category','recommendation','reason']
    dest.mkdir(parents=True,exist_ok=True);out=dest/('G1_final_inventory_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
    csvwrite(out/'inventory.csv',rows,fields)
    csvwrite(out/'largest_files.csv',sorted(rows,key=lambda r:r['size_bytes'],reverse=True)[:300],fields)
    csvwrite(out/'videos.csv',[r for r in rows if r['extension'] in VIDEOS],fields)
    csvwrite(out/'checkpoints.csv',[r for r in rows if r['extension'] in MODELS],fields)
    csvwrite(out/'exact_duplicates.csv',sorted([r for r in rows if r['duplicate_group']],key=lambda r:r['duplicate_group']),fields)
    csvwrite(out/'pinned_dependencies.csv',pins,['scope','path','expected_sha256','actual_sha256','status'])
    csvwrite(out/'filename_references.csv',refs,['scope','path','reference_scope','reference_path'])
    breakdown=collections.defaultdict(lambda:collections.defaultdict(lambda:{'files':0,'logical_bytes':0}))
    for r in rows:
        for key in ('TOTAL',r['category']):g=breakdown[r['scope']][key];g['files']+=1;g['logical_bytes']+=r['size_bytes']
    unique={r['inode']:r for r in rows if r['kind']=='file'}
    summary=dict(roots={k:str(v) for k,v in locations.items()},scope_breakdown={k:dict(v) for k,v in breakdown.items()},file_count=len(rows),logical_bytes=sum(r['size_bytes'] for r in rows),allocated_unique_bytes=sum(r['allocated_bytes'] for r in unique.values()),free_bytes={k:shutil.disk_usage(v).free for k,v in locations.items() if v.is_dir()},pin_counts=dict(collections.Counter(p['status'] for p in pins)),scan_errors=errors,note='Read-only inventory. No file contents in ZIP. Hash equality does not authorize removing distinct paths. Missing/mismatched dependencies require review. Archive size is not reclaimable disk space without off-drive storage.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    zpath=out/'G1_final_cleanup_review.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.iterdir()):
            if p!=zpath:z.write(p,p.name)
    with zipfile.ZipFile(zpath) as z:assert z.testzip() is None
    for scope,b in breakdown.items():print(f'{scope:22s} {b["TOTAL"]["files"]:7d} files {b["TOTAL"]["logical_bytes"]/2**30:8.3f} GiB')
    print('Pinned checks:',summary['pin_counts'],'scan errors:',len(errors));print('No research files changed. Upload:',zpath)

if __name__=='__main__':main()
