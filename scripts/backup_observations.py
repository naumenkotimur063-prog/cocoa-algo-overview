"""Back up observations and source, excluding credentials and large market caches."""
import argparse
import os
import tarfile
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def backup(root, destination):
    destination.mkdir(parents=True,exist_ok=True)
    files=[]
    for folder in ('src','scripts','deploy','tests','config'):
        files.extend(p for p in (root/folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.name != '.env')
    for pattern in ('*.csv','*.json','*.log','forward_test_start.txt'):
        files.extend((root/'data').glob(pattern))
    files.extend(p for p in [root/'README.md',root/'requirements.txt'] if p.exists())
    archive=destination/f'cocoa-observations-{datetime.now():%Y%m%d-%H%M%S-%f}.tar.gz'
    # exclusive creation and private permissions before any content is written
    fd=os.open(archive,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'wb') as raw, tarfile.open(fileobj=raw,mode='w:gz') as tar:
        for p in sorted(set(files)):
            if p.is_file() and not p.is_symlink():
                tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
    return archive


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',required=True,type=Path)
    args=parser.parse_args()
    print(backup(ROOT,args.destination))
