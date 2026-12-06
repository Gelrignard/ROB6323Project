#!/usr/bin/env python3
"""Permanently purge only the 488 audited files after successful consolidation.
Default is read-only. --apply permanently deletes verified historical files.
Do not run while training/evaluation or consolidation is active.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import stat
import sys

EXPECTED='b8dafd7ddd616786576afdb9f1f142660bd712a182f907c96fb39d716db72520'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def require(condition,message):
    if not condition: raise RuntimeError(message)

def regular(p):
    return stat.S_ISREG(p.lstat().st_mode)

def copy_verified(src,dst):
    h=sha(src)
    if os.path.lexists(dst):
        require(regular(dst) and sha(dst)==h, f'Evidence destination collision: {dst}')
    else:
        with src.open('rb') as r,dst.open('xb') as w:
            shutil.copyfileobj(r,w);w.flush();os.fsync(w.fileno())
        require(sha(dst)==h,f'Evidence copy mismatch: {dst}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true')
    a=p.parse_args()
    home=Path.home().resolve();root=home/'isaac'/'g1_wind_sac_14dof'
    scripts=root/'G1script';source=scripts/'g1_final_consolidate.py'
    require(root.is_dir() and root.resolve()==root and scripts.is_dir() and not scripts.is_symlink(),'Expected consolidated project and G1script. Complete original consolidation first.')
    require(regular(source) and sha(source)==EXPECTED,'Consolidation script missing or SHA-256 mismatch.')
    m=runpy.run_path(str(source));data=m['DATA'];archive=root/m['ARCHIVE'];files=archive/'files';journal=archive/'cleanup_journal.jsonl';plan=archive/'archive_plan.csv';lock=archive/'.cleanup.lock'
    evidence=root/'Research_evidence'/'Cleanup_20261204'
    require(len(data['plan'])==488 and len(data['pins'])==38,'Unexpected archive plan.')
    require(all(x.is_dir() and not x.is_symlink() for x in (root/'Archive',archive,files)),'Audited archive missing or not a regular directory. Nothing deleted.')
    require(all(regular(x) for x in (journal,plan,lock)),'Consolidation metadata missing. Complete consolidation first.')
    require(not (root/'Research_evidence').is_symlink() and not evidence.is_symlink(),'Evidence path is a symlink.')
    with lock.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m['pins_check'](root,home,scripts)
        active,done=m['plan_archive'](root,m['journal_read'](journal))
        require(not active and len(done)==488,'Original consolidation must be fully completed first.')
        expected={files/m['rel'](r['path']) for r in data['plan']}
        actual=set()
        for d,ds,fs in os.walk(files,followlinks=False):
            for n in ds:require(not (Path(d)/n).is_symlink(),f'Symlink directory in archive: {Path(d)/n}')
            for n in fs:
                q=Path(d)/n;require(regular(q),f'Unexpected nonregular archive file: {q}');actual.add(q)
        require(actual==expected,'Unexpected or missing files inside audited archive. No deletion performed.')
        require(set(archive.iterdir())=={files,journal,plan,lock},'Unexpected files in archive directory. No deletion performed.')
        # Protect live presentation symlinks, including outside the generated gallery.
        gallery=root/'Presentation_videos'/'Core_selected'
        require(gallery.is_dir() and not gallery.is_symlink(),'Core video gallery missing.')
        for r in data['video_index']:
            if r['status']=='active':require((root/m['rel'](r['path'])).is_file(),f'Missing retained video: {r["path"]}')
        for q in gallery.iterdir():
            require(q.is_file() and archive not in q.resolve().parents,f'Broken or archive-dependent gallery entry: {q}')
        total=sum(q.stat().st_size for q in expected)
        print(f'Verified {len(expected)} archived files / {total/1e9:.3f} GB; retained dependencies and video links intact.')
        print('Other Archive subfolders will NOT be removed.')
        if not a.apply:
            print('DRY RUN: no deletion. Run again with --apply to permanently delete the audited archive.');return
        evidence.mkdir(parents=True,exist_ok=True)
        copy_verified(plan,evidence/'archive_plan.csv');copy_verified(journal,evidence/'cleanup_journal.jsonl')
        record=evidence/'purge_manifest.json'
        require(not os.path.lexists(record),'A purge manifest already exists; inspect it before proceeding.')
        with record.open('x') as w:
            json.dump({'status':'purge_authorized','plan_sha256':sha(plan),'files':len(expected),'bytes':total},w,indent=2);w.flush();os.fsync(w.fileno())
        shutil.rmtree(files)
        # Keep the original plan and journal outside Archive before removing metadata.
        journal.unlink();plan.unlink()
        m['pins_check'](root,home,scripts)
        with record.open('w') as w:
            json.dump({'status':'purged','files':len(expected),'bytes':total},w,indent=2)
        lock.unlink();archive.rmdir()
    try:(root/'Archive').rmdir()
    except OSError:print('Other archive content remains; preserved because it was not included in the audited 488-file plan.')
    print(f'SUCCESS: permanently removed {len(expected)} files / {total/1e9:.3f} GB. Audit metadata: {evidence}')

if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError,ValueError) as e:
        print('STOP:',e,file=sys.stderr);sys.exit(1)
