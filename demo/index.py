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
    def __init__(self, probes=None):
        self.pos=np.memmap(offsets,dtype=np.int64,mode='r')
        self.shards=[np.load(p,mmap_mode='r') for p in sorted(Path('models/index').glob('shard_index_*.npy'))]
        assert self.shards and all(x.dtype==np.float16 and x.shape[1]==1024 and x.flags.c_contiguous for x in self.shards)
        assert sum(map(len,self.shards))==len(self.pos)-1, 'Corpus/index count mismatch'
        lib=ct.CDLL('demo/scan.so')
        self.scan=lib.scan
        self.scan.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
        self.scan.restype=None

        self.threads=int(os.getenv('SCAN_THREADS','16'))
        self.probes=int(os.getenv('IVF_PROBES','128')) if probes is None else probes
        path=wiki.with_name('ivf.npz')
        if not path.exists():
            self.probes=0
        if self.probes:
            import faiss
            sizes=np.array(list(map(len,self.shards)))
            self.stride=int(sizes[0])
            with np.load(path) as data:
                centers=data['centers']
                self.ptr=data['offsets']
                self.ids=data['ids']
                valid=np.array_equal(data['sizes'],sizes) and np.all(sizes[:-1]==self.stride)
                valid=valid and sizes[-1]<=self.stride and centers.shape[1:]==(1024,)
                valid=valid and self.ptr.shape==(len(centers)+1,) and self.ptr.dtype==np.int64
                valid=valid and self.ptr[0]==0 and self.ptr[-1]==len(self.ids)==sizes.sum()
                valid=valid and np.all(np.diff(self.ptr)>=0) and 0<self.probes<=len(centers)
                valid=valid and self.ids.dtype==np.int32 and self.ids.shape==(sizes.sum(),)
                if not valid or self.ids.min()<0 or self.ids.max()>=sizes.sum():
                    raise ValueError('Invalid IVF index or shard layout')
            self.quantizer=faiss.IndexFlatIP(1024)
            self.quantizer.add(centers)
            self.addresses=np.array([x.ctypes.data for x in self.shards],dtype=np.uintp)
            self.gather=lib.scan_ids
            self.gather.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,
                                  ct.c_void_p,ct.c_void_p,ct.c_int]
            self.gather.restype=None

    def _candidates(self,q,k,probes):
        _,clusters=self.quantizer.search(q[None],probes)
        ids=np.concatenate([self.ids[self.ptr[i]:self.ptr[i+1]] for i in clusters[0]])
        if len(ids)<k:
            return self._exact(q,k)
        # Sort for better page locality. Score every shortlisted row in FP32.
        ids.sort()
        scores=np.empty(len(ids),dtype='f')
        self.gather(self.addresses.ctypes.data,self.stride,ids.ctypes.data,len(ids),
                    q.ctypes.data,scores.ctypes.data,self.threads)
        return [(float(scores[j]),int(ids[j])) for j in np.argpartition(scores,-k)[-k:]]

    def _exact(self,q,k):
        best=[]
        base=0
        for x in self.shards:
            scores=np.empty(len(x),dtype='f')
            self.scan(x.ctypes.data,len(x),q.ctypes.data,scores.ctypes.data,self.threads)
            best.extend((float(scores[j]),base+int(j)) for j in np.argpartition(scores,-k)[-k:])
            base+=len(x)
        return best

    def search(self,query,k=3,probes=None):
        q=np.asarray(query,dtype='f').reshape(1024)
        norm=np.linalg.norm(q)
        if not np.isfinite(norm) or norm==0:
            raise ValueError('Invalid query vector')
        q=np.ascontiguousarray(q/norm)
        probes=self.probes if probes is None else probes
        if probes and (not self.probes or not 0<probes<=self.quantizer.ntotal):
            raise ValueError('Invalid IVF probe count')
        best=self._candidates(q,k,probes) if probes else self._exact(q,k)
        with wiki.open('rb') as f:
            for score,i in sorted(best,reverse=True)[:k]:
                f.seek(self.pos[i])
                yield str(i),json.loads(f.readline())['contents'],score


if __name__=='__main__':
    build_offsets()
    print('Documents:',offsets.stat().st_size//8-1)
