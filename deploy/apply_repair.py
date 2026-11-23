"""Apply a hash-checked staged repair. Never touches .env or trading unit commands."""
import grp
import hashlib
import json
import os
import pwd
import shutil
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path

ROOT=Path('/opt/cocoa-algo')
STAGE=Path(__file__).resolve().parents[1]
PY=ROOT/'.venv/bin/python'


def run(*args, cwd=STAGE):
    subprocess.run(list(map(str,args)),cwd=cwd,check=True)


def main():
    manifest=json.loads((STAGE/'repair_manifest.json').read_text())
    for row in manifest:
        rel=Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts or '.env' in rel.parts:
            raise RuntimeError('Forbidden deployment path')
        source=STAGE/rel
        target=ROOT/rel
        if not target.resolve().is_relative_to(ROOT.resolve()) or target.is_symlink():
            raise RuntimeError('Unsafe target')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError(f'Package checksum mismatch: {rel}')
        existing=hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
        if existing!=row['expected_server_sha256']:
            raise RuntimeError(f'Server changed since snapshot: {rel}')
    run(PY,'-m','unittest','discover','-s','tests','-v')
    run('systemd-analyze','verify',STAGE/'deploy/systemd/cocoa-backup.service',STAGE/'deploy/systemd/cocoa-backup.timer')
    backup_dir=Path('/var/backups/cocoa-algo')
    backup_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
    os.chmod(backup_dir,0o700)
    backup=backup_dir/f'pre-repair-{datetime.now():%Y%m%d-%H%M%S}.tar.gz'
    oldmask=os.umask(0o077)
    try:
        with tarfile.open(backup,'x:gz') as tar:
            for folder in ('src','scripts','deploy','tests','config'):
                if (ROOT/folder).exists():
                    tar.add(ROOT/folder,arcname=folder,filter=lambda info: None if '__pycache__' in info.name or Path(info.name).name=='.env' else info)
            for p in (ROOT/'data').iterdir():
                if p.is_file() and p.suffix in ('.csv','.json','.log','.txt'):
                    tar.add(p,arcname='data/'+p.name)
    finally:
        os.umask(oldmask)
    originals={row['path']:(ROOT/row['path']).read_bytes() if (ROOT/row['path']).exists() else None for row in manifest}
    uid,gid=pwd.getpwnam('cocoa').pw_uid,grp.getgrnam('cocoa').gr_gid
    try:
        for row in manifest:
            target=ROOT/row['path']
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_name(target.name+'.repair-tmp')
            shutil.copyfile(STAGE/row['path'],tmp)
            os.chmod(tmp,0o644)
            os.chown(tmp,uid,gid)
            os.replace(tmp,target)
        for name in ('cocoa-backup.service','cocoa-backup.timer'):
            shutil.copyfile(ROOT/'deploy/systemd'/name,Path('/etc/systemd/system')/name)
        run(PY,'-m','unittest','discover','-s','tests','-v',cwd=ROOT)
        run('systemctl','daemon-reload')
        run('systemctl','enable','--now','cocoa-backup.timer')
        # Existing shadow sessions deliberately finish with the code already loaded.
        print(f'APPLIED; pre-repair backup={backup}; no trading services restarted',flush=True)
    except BaseException:
        for name,content in originals.items():
            target=ROOT/name
            if content is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(content)
                os.chown(target,uid,gid)
        raise


if __name__=='__main__':
    main()
