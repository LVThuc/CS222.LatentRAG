import ctypes as ct
import json
import os
from pathlib import Path
import numpy as np

wiki = Path('models/wiki/wiki18_100w.jsonl')
offsets = wiki.with_suffix('.offsets')


def build_offsets():
    tmp = offsets.with_suffix('.tmp')
    pos = 0
    with wiki.open('rb') as source, tmp.open('wb') as out:
        np.array([0],dtype=np.int64).tofile(out)
        while block := source.read(32<<20):
            ends = np.flatnonzero(np.frombuffer(block, dtype='u1')==10)
            (ends + pos + 1).tofile(out)
            pos += len(block)
        if block_end_missing(pos):
            np.array([pos],dtype=np.int64).tofile(out)
    tmp.replace(offsets)


def block_end_missing(pos):
    with wiki.open('rb') as source:
        source.seek(pos-1)
        return source.read(1)!=b'\n'


class Index:
    def __init__(self):
        self.pos=np.memmap(offsets,dtype=np.int64,mode='r')
        self.shards=[np.load(p,mmap_mode='r') for p in sorted(Path('models/index').glob('shard_index_*.npy'))]
        assert self.shards and all(x.dtype==np.float16 and x.shape[1]==1024 and x.flags.c_contiguous for x in self.shards)
        assert sum(map(len,self.shards))==len(self.pos)-1, 'Corpus/index count mismatch'
        self.scan=ct.CDLL('demo/scan.so').scan
        self.scan.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
        self.scan.restype=None

    def search(self,query,k=3):
        q=np.asarray(query,dtype='f').reshape(1024)
        q=np.ascontiguousarray(q/np.linalg.norm(q))
        best=[]
        base=0
        for x in self.shards:
            scores=np.empty(len(x),dtype='f')
            self.scan(x.ctypes.data,len(x),q.ctypes.data,scores.ctypes.data,int(os.getenv('SCAN_THREADS','16')))
            best.extend((float(scores[j]),base+int(j)) for j in np.argpartition(scores,-k)[-k:])
            base+=len(x)
        with wiki.open('rb') as f:
            for score,i in sorted(best,reverse=True)[:k]:
                f.seek(self.pos[i])
                yield str(i),json.loads(f.readline())['contents'],score


if __name__=='__main__':
    build_offsets()
    print('Documents:',offsets.stat().st_size//8-1)
