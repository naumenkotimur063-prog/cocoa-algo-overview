"""Atomic storage and process locks, shared by journals and execution."""
import json
import os
import tempfile


class FileLock:
    def __init__(self, path, blocking=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                self.file.seek(0, os.SEEK_END)
                if not self.file.tell():
                    self.file.write(b'0')
                    self.file.flush()
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BaseException:
            self.file.close()
            raise

    def close(self):
        if self.file.closed:
            return
        if os.name == 'nt':
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def atomic_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.parquet', dir=path.parent)
    os.close(fd)
    try:
        frame.to_parquet(name, index=False)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def append_csv(path, rows, columns, keys, sort):
    """Merge under a lock; measured existing rows take priority over backfill."""
    import pandas as pd
    if not rows:
        return
    with FileLock(path.with_suffix(path.suffix+'.lock')):
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
        new = pd.DataFrame(rows).reindex(columns=columns)
        if not old.empty:
            existing = set(map(tuple, old[keys].astype(str).to_numpy()))
            new = new[[tuple(row) not in existing for row in new[keys].astype(str).to_numpy()]]
        out = pd.concat([old, new], ignore_index=True).reindex(columns=columns)
        out = out.drop_duplicates(keys, keep='first').sort_values(sort, kind='stable')
        atomic_text(path, out.to_csv(index=False))
