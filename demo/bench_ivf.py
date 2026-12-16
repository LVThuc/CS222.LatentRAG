"""Measure top-three overlap and warm retrieval time for a small query set."""
from time import perf_counter
import numpy as np
from omegaconf import OmegaConf
from retriever.encoder import Encoder
from demo.index import Index

queries = [
    'capital of France', 'river that flows through Paris', 'Mary Shelley birthplace',
    'Who wrote The Little Prince?', 'birthplace of Antoine de Saint-Exupéry',
    'Ganymede planet', 'director of Titanic 1997', 'Mars atmosphere',
    'population of Melbourne', 'first president of South Africa',
    'Thủ đô của Việt Nam', 'Nguyễn Du sinh ra ở đâu?',
    'Swiss patent office Einstein', 'largest lake in Africa',
    'When did the Berlin Wall fall?', 'world chess champion 1972',
]


def compare(vectors):
    index=Index()
    assert index.probes
    tests=[0,32,64,128,256,512]
    times={p:[] for p in tests}
    hits={p:[] for p in tests}
    # Establish page residency with the same search used by the previous demo.
    list(index.search(vectors[0],probes=0))
    for number,q in enumerate(vectors):
        for p in tests:
            start=perf_counter()
            rows=list(index.search(q,probes=p))
            times[p].append((perf_counter()-start)*1000)
            ids=[row[0] for row in rows]
            if not p:
                exact=ids
            hits[p].append((ids[0]==exact[0],len(set(ids)&set(exact))/3))
        print('finished',number+1,flush=True)
    print('probes, top1 agreement, recall@3, median ms, p95 ms')
    for p in tests:
        print(p,*np.mean(hits[p],axis=0).round(3),*np.percentile(times[p],[50,95]).round(1))


if __name__=='__main__':
    cfg=OmegaConf.load('models/adapter/training_config.yaml')
    cfg.retriever.encoder_name_or_path='models/encoder'
    cfg.retriever.attn_implementation='sdpa'
    encoder=Encoder.load(cfg).eval()
    compare(encoder.single_batch_encode(queries))
