"""Resume pinned checkpoint downloads or, with WIKI_ONLY=1, fetch Wiki18."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

BLOCK = 64 * 1024**2
manifest = json.loads(Path(__file__).with_name('wiki.json' if os.getenv('WIKI_ONLY') else 'manifest.json').read_text())


def part(job):
    url, path, start, stop = job
    marker = path.with_suffix(path.suffix + f'.{start}.ok')
    if marker.exists():
        return
    for attempt in range(6):
        with tempfile.TemporaryFile(dir=path.parent) as tmp:
            result = subprocess.run(['curl','-fsSL','--connect-timeout','20','--speed-limit','1024',
                                     '--speed-time','60','-r',f'{start}-{stop-1}',url],stdout=tmp)
            if result.returncode == 0 and tmp.tell() == stop-start:
                tmp.seek(0)
                with path.open('r+b') as f:
                    f.seek(start)
                    while data := tmp.read(1024**2):
                        f.write(data)
                marker.touch()
                return
        time.sleep(2**attempt)
    raise IOError((path,start))


def verify(path, size, sha):
    if not path.exists() or path.stat().st_size != size:
        return False
    if sha:
        with path.open('rb') as f:
            h=hashlib.sha256()
            while data := f.read(4*1024**2):
                h.update(data)
        return h.hexdigest()==sha
    return True


with cf.ThreadPoolExecutor(int(os.getenv('WORKERS', '12'))) as pool:
    for name, spec in manifest.items():
        jobs=[]
        paths=[]
        for file,(size,sha) in spec['files'].items():
            dest=Path('models',name,file)
            if verify(dest,size,sha):
                continue
            dest.parent.mkdir(exist_ok=True,parents=True)
            path=dest.with_name(dest.name+'.partial')
            path.touch()
            paths.append((path,dest,size,sha))
            url=f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{file}"
            for start in range(0,size,BLOCK):
                jobs.append((url,path,start,min(size,start+BLOCK)))
        for i, task in enumerate(cf.as_completed([pool.submit(part,j) for j in jobs]),1):
            task.result()
            print(name,i,len(jobs),flush=True)
        for path,dest,size,sha in paths:
            for marker in path.parent.glob(path.name+'.*.ok'):
                marker.unlink()
            if not verify(path,size,sha):
                raise IOError(path)
            path.replace(dest)
        print(name,'verified',flush=True)
