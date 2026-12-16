"""Build spherical IVF postings without copying or modifying Wiki18 vectors."""
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import normalize

OUT = Path("models/wiki/ivf.npz")
CLUSTERS = 16384
BATCH = 4096


@torch.inference_mode()
def build():
    start = time.monotonic()
    rng = np.random.default_rng(42)
    paths = sorted(Path("models/index").glob("shard_index_*.npy"))
    shards = [np.load(p, mmap_mode="r") for p in paths]
    sizes = np.array([len(x) for x in shards])
    assert sizes.sum() == 21015324
    # Sample proportionately from each shard, in row order for file locality.
    sample = torch.empty((sum((sizes+39)//40),1024),device='cuda',dtype=torch.float16)
    at = 0
    for x in shards:
        ids = np.sort(rng.choice(len(x), (len(x)+39)//40, replace=False))
        sample[at:at+len(ids)] = torch.from_numpy(x[ids]).cuda()
        at += len(ids)
    sample = normalize(sample.float()).half()
    centers = sample[rng.choice(len(sample), CLUSTERS, replace=False)]
    for epoch in range(12):
        sums = torch.zeros_like(centers, dtype=torch.float32)
        old = centers.T.contiguous()
        for batch in sample.split(BATCH):
            nearest = (batch @ old).argmax(1)
            sums.index_add_(0,nearest,batch.float())
        empty = sums.norm(dim=1)==0
        centers = normalize(sums).half()
        centers[empty] = sample[:int(empty.sum())]
        print("epoch",epoch+1,"elapsed",round(time.monotonic()-start),flush=True)
    del sample
    labels = np.empty(sizes.sum(),dtype=np.int32)
    at = 0
    transposed = centers.T.contiguous()
    for i,x in enumerate(shards):
        # A positive scalar per document does not affect its winning centroid.
        block = torch.from_numpy(x.copy()).cuda()
        assignment = torch.cat([(b @ transposed).argmax(1) for b in block.split(BATCH)])
        labels[at:at+len(x)] = assignment.cpu().numpy()
        at += len(x)
        if i%10==0:
            print("shard",i+1,"elapsed",round(time.monotonic()-start),flush=True)
    offsets = np.r_[0,np.cumsum(np.bincount(labels,minlength=CLUSTERS))]
    ids = np.argsort(labels,kind='stable').astype(np.int32)
    tmp = OUT.with_suffix('.tmp.npz')
    np.savez(tmp,centers=centers.float().cpu().numpy(),offsets=offsets,ids=ids,sizes=sizes)
    tmp.replace(OUT)
    print("Built",OUT,"in",time.monotonic()-start)


if __name__=="__main__":
    build()
