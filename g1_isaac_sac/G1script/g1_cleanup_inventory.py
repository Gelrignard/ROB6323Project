#!/usr/bin/env python3
"""Read-only inventory of G1 research files; writes a small review ZIP outside the project."""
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

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    ap.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    ap.add_argument('--output',type=Path,default=Path.home()/'Downloads')
    ap.add_argument('--skip-hashes',action='store_true',help='Skip exact duplicate detection')
    ap.add_argument('--skip-video-probe',action='store_true')
    a=ap.parse_args();root=a.root.resolve();dest=a.output.resolve()
    if not root.is_dir() or root==Path('/') or root==Path.home(): ap.error('Provide the actual project directory')
    if dest==root or root in dest.parents: ap.error('Output must be outside the project')
    dest.mkdir(parents=True,exist_ok=True);out=dest/('G1_cleanup_inventory_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
    print('Scanning',root,flush=True);rows,errors=scan(root)
    byrun=collections.defaultdict(list)
    for r in rows:
        p=Path(r['path']); m=re.fullmatch(r'(.*?)[_-](\d+)',p.stem)
        if r['kind']=='file' and r['extension'] in MODELS and m: byrun[(str(p.parent),m[1],p.suffix)].append((int(m[2]),r['path']))
    latest={max(v)[1] for v in byrun.values()}
    for r in rows:r['category'],r['recommendation'],r['reason']=classify(r,latest)
    candidates=[r for r in rows if r['kind']=='file' and r['extension'] in VIDEOS|MODELS|RAW|ARCHIVES]
    if not a.skip_hashes:
        groups=collections.defaultdict(list)
        for r in candidates:groups[r['size_bytes']].append(r)
        groupnum=0
        for size,group in sorted(groups.items(),reverse=True):
            if len(group)<2:continue
            hashes=collections.defaultdict(list)
            for r in group:
                p=root/r['path']
                try:
                    before=p.lstat()
                    if not stat.S_ISREG(before.st_mode) or before.st_size!=r['size_bytes'] or before.st_mtime_ns!=r['mtime_ns']:raise OSError('file changed since scan')
                    h=digest(p);after=p.lstat()
                    if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):raise OSError('file changed during hashing')
                    r['sha256']=h;hashes[h].append(r)
                except OSError as e:errors.append(f'{p}: {e}')
            for h,dups in hashes.items():
                if len(dups)<2:continue
                groupnum+=1
                for r in dups:r['duplicate_group']=f'D{groupnum:05d}'
    # Search source/config text for references to actual binary filenames. This is a conservative hint, not a dependency proof.
    names=collections.defaultdict(list)
    for r in candidates:names[Path(r['path']).name].append(r)
    referenced=collections.defaultdict(set)
    search_paths=[root/r['path'] for r in rows if r['kind']=='file' and r['extension'] in {'.py','.json','.yaml','.yml','.sh','.toml'} and r['size_bytes']<=4*1024*1024 and not {'.git','.venv'}.intersection(Path(r['path']).parts)]
    if a.scripts.is_dir():
        search_paths.extend(p for p in a.scripts.glob('*.py') if p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024*1024)
    if names:
        pattern=re.compile(r'(?<![\w.-])(?:'+'|'.join(re.escape(n) for n in sorted(names,key=len,reverse=True))+r')(?![\w.-])')
        for p in search_paths:
            try:
                s=p.read_text(encoding='utf-8',errors='replace')
                for name in set(pattern.findall(s)):
                    for r in names[name]:referenced[r['path']].add(str(p))
            except OSError as e:errors.append(f'{p}: {e}')
    refrows=[]
    for r in candidates:
        refs=referenced[r['path']]
        if refs:
            r['recommendation']='KEEP_REVIEW_REFERENCE';r['reason']+='; filename occurs in source/config (possibly historical or ambiguous)'
            if r['path'] in PINNED:r['recommendation']='KEEP'
            for ref in sorted(refs):refrows.append(dict(path=r['path'],reference_file=ref))
    videos=[];probe=shutil.which('ffprobe') if not a.skip_video_probe else None
    for r in rows:
        if r['category']!='video':continue
        v=dict(r,duration_sec='',width='',height='',probe_status='not run')
        if probe:
            try:
                q=subprocess.run([probe,'-v','error','-select_streams','v:0','-show_entries','stream=width,height:format=duration','-of','json',str(root/r['path'])],capture_output=True,text=True,timeout=15,check=True)
                x=json.loads(q.stdout);stream=(x.get('streams') or [{}])[0];v.update(duration_sec=x.get('format',{}).get('duration',''),width=stream.get('width',''),height=stream.get('height',''),probe_status='ok')
            except (OSError,subprocess.SubprocessError,ValueError) as e:v['probe_status']=str(e)
        videos.append(v)
    fields=list(rows[0]) if rows else ['path','size_bytes','allocated_bytes','mtime_ns','kind','extension','hardlinks','inode','sha256','duplicate_group','category','recommendation','reason']
    csvwrite(out/'inventory.csv',rows,fields)
    csvwrite(out/'largest_files.csv',sorted(rows,key=lambda r:r['size_bytes'],reverse=True)[:250],fields)
    csvwrite(out/'videos.csv',videos,fields+['duration_sec','width','height','probe_status'])
    csvwrite(out/'checkpoints.csv',[r for r in rows if r['extension'] in MODELS],fields)
    csvwrite(out/'raw_and_archives.csv',[r for r in rows if r['extension'] in RAW|ARCHIVES],fields)
    csvwrite(out/'exact_duplicates.csv',sorted([r for r in rows if r['duplicate_group']],key=lambda r:r['duplicate_group']),fields)
    csvwrite(out/'filename_references.csv',refrows,['path','reference_file'])
    categories=collections.defaultdict(lambda:{'files':0,'logical_bytes':0});folders=collections.defaultdict(lambda:{'files':0,'logical_bytes':0})
    for r in rows:
        for group in [categories[r['category']],folders[r['path'].split('/')[0]]]:group['files']+=1;group['logical_bytes']+=r['size_bytes']
    unique={r['inode']:r for r in rows if r['kind']=='file'}
    summary=dict(root=str(root),scripts=str(a.scripts),files=len(rows),logical_bytes=sum(r['size_bytes'] for r in rows),allocated_regular_file_bytes=sum(r['allocated_bytes'] for r in unique.values()),categories=dict(categories),top_level=dict(folders),free_bytes=shutil.disk_usage(root).free,pinned={k:{'purpose':v,'present':(root/k).is_file()} for k,v in PINNED.items()},scan_errors=errors,duplicate_detection=not a.skip_hashes,video_probe=bool(probe),note='Read-only inventory; no files moved or deleted. Logical size is not guaranteed reclaimable space; references are heuristic and duplicates may have required distinct paths.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    zpath=out/'G1_cleanup_review.zip'
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.iterdir()):
            if p!=zpath:z.write(p,p.name)
    print('\nCategory breakdown (GiB):')
    for k,v in sorted(categories.items(),key=lambda kv:kv[1]['logical_bytes'],reverse=True):print(f'{k:30} {v["files"]:7d} files {v["logical_bytes"]/2**30:8.3f} GiB')
    print('Scan errors:',len(errors));print('No project files modified. Upload:',zpath)

if __name__=='__main__':main()
