#!/usr/bin/env python3
"""Read-only inventory and independently extractable ZIP parts for G1 evaluation data."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import zipfile

PINNED = {
    'g1_mesh_audit_20261130_113428_339661.zip',
    'g1_adaptive_gpu_wake.json', 'g1_adaptive_gpu_wake.npz',
    'g1_adaptive_surface_gpu.json', 'g1_adaptive_surface_gpu.npz',
}
TEXT = {'.json', '.jsonl', '.csv', '.txt', '.log', '.md', '.py', '.yaml', '.yml', '.toml', '.ini', '.tsv'}
CHUNK = 4 * 1024 * 1024


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def signature(p):
    s = p.stat()
    return s.st_size, s.st_mtime_ns, s.st_ino, s.st_dev


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.home()/'isaac/g1_wind_sac_14dof/Shielding eval')
    ap.add_argument('--out', type=Path, default=Path.home()/'Downloads/G1_shielding_upload')
    ap.add_argument('--mode', choices=['metadata', 'raw', 'all'], default='metadata')
    ap.add_argument('--max-mib', type=int, default=200)
    a = ap.parse_args()
    root, out = a.root.resolve(strict=True), a.out.resolve()
    if not root.is_dir() or out == root or root in out.parents:
        ap.error('Output must be outside the input directory.')
    if not 2 <= a.max_mib <= 4000:
        ap.error('--max-mib must be 2..4000.')
    if out.exists():
        ap.error('Output already exists; choose a new --out to avoid overwriting.')
    limit = a.max_mib * 1024**2
    budget = limit - 1024**2  # ZIP directory/header safety margin
    out.mkdir(parents=True)
    rows, skipped = [], []
    print('Inventorying and hashing all files; nothing in the source folder is modified.', flush=True)
    for folder, dirs, files in os.walk(root, followlinks=False):
        folder = Path(folder)
        for name in sorted(dirs):
            p = folder/name
            if p.is_symlink():
                skipped.append((p.relative_to(root).as_posix(), 'symlink directory'))
        dirs[:] = sorted(n for n in dirs if not (folder/n).is_symlink())
        for name in sorted(files):
            p = folder/name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink() or not p.is_file():
                skipped.append((rel, 'symlink or nonregular file'))
                continue
            before = signature(p)
            h = digest(p)
            if signature(p) != before:
                raise RuntimeError(f'Input changed during inventory: {rel}. Stop active simulations and rerun into a new output.')
            meta = p.suffix.lower() in TEXT or (p.suffix.lower()=='.zip' and 'review' in p.name.lower())
            selected = a.mode == 'all' or (a.mode == 'metadata' and meta) or (a.mode == 'raw' and not meta)
            rows.append(dict(path=rel, bytes=before[0], sha256=h, mtime_ns=before[1], category='metadata' if meta else 'raw', pinned_dependency=rel in PINNED, selected=selected, archive='', signature=before))
            if len(rows)%100==0: print(f'  {len(rows)} files hashed', flush=True)
    rows.sort(key=lambda r:r['path'])
    parts=[]; group=[]; used=0
    for r in rows:
        if not r['selected']: continue
        estimate = r['bytes'] + 512 + 4*len(r['path'].encode('utf-8'))
        if estimate > budget:
            r['archive']='OVERSIZE_NOT_PACKED'; continue
        if group and used+estimate>budget:
            parts.append(group); group=[]; used=0
        group.append(r); used+=estimate
    if group: parts.append(group)
    # Check spare disk before copying data. Stored archives avoid expensive recompression of NPZ/video.
    required = sum(r['bytes'] for g in parts for r in g) + len(parts)*1024**2 + 16*1024**2
    if shutil.disk_usage(out).free < required:
        raise RuntimeError(f'Insufficient free disk for selected parts: need about {required/1024**3:.2f} GiB.')
    for i,g in enumerate(parts,1):
        name=f'Shielding_{a.mode}_{i:03d}.zip'; tmp=out/(name+'.tmp'); dest=out/name
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for r in g:
                p=root/r['path']
                if p.is_symlink() or signature(p)!=r['signature']:
                    raise RuntimeError(f'Input changed: {r["path"]}')
                h=hashlib.sha256()
                with p.open('rb') as src,z.open('Shielding eval/'+r['path'],'w',force_zip64=True) as dst:
                    while block:=src.read(CHUNK):
                        h.update(block); dst.write(block)
                if h.hexdigest()!=r['sha256'] or signature(p)!=r['signature']:
                    raise RuntimeError(f'Input changed while copying: {r["path"]}')
        if tmp.stat().st_size>limit: raise RuntimeError(f'Part exceeds requested cap: {tmp}')
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise RuntimeError(f'ZIP CRC failed: {tmp}')
            if len(z.infolist())!=len(g): raise RuntimeError(f'ZIP member count mismatch: {tmp}')
        tmp.rename(dest)
        for r in g:r['archive']=name
        print(f'{name}: {dest.stat().st_size/1024**2:.2f} MiB, {len(g)} files',flush=True)
    fields=['path','bytes','sha256','mtime_ns','category','pinned_dependency','selected','archive']
    with (out/'inventory.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with (out/'skipped.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['path','reason']);w.writerows(skipped)
    with (out/'PART_SHA256SUMS').open('x',encoding='utf-8') as f:
        for p in sorted(out.glob('*.zip')): f.write(f'{digest(p)}  {p.name}\n')
    oversized=[r for r in rows if r['archive']=='OVERSIZE_NOT_PACKED']
    print(f'Complete: {len(rows)} files, {sum(r["bytes"] for r in rows)/1024**3:.2f} GiB source, {len(parts)} ZIP parts.')
    print(f'Inventory: {out}/inventory.csv')
    if oversized:
        print(f'{len(oversized)} oversized files NOT packed; listed in inventory.csv. Use a larger cap or request a targeted split.')
    if skipped:print(f'{len(skipped)} skipped symlinks/nonregular files; see skipped.csv.')
    print('Upload inventory.csv and metadata ZIP parts first. Keep original raw data and checkpoints.')

if __name__=='__main__': main()
