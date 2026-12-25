"""Evaluator only, after scores are final. Never staged in the retrieval worker."""
from pathlib import Path
import re
import numpy as np

def links(photos,queries):
    table={(p.parent.name,p.stem):i for i,p in enumerate(photos)}
    assert len(photos)==len(table)==17100
    src=[table[(p.parent.name,re.sub(r'-[0-9]+$','',p.stem))] for p in queries]
    assert len(src)==14179 and len(set(src))==2500
    return src

MODES=('CLIP', 'FP', 'Qproj', 'P01', 'Psham', 'Drop', 'Photo', 'Parallel', 'Rotate', 'Angle', 'Both', 'B10', 'VP', 'VQ', 'VV', 'Support', 'EarlyParallel', 'LateStart', 'A11', 'Sketch', 'OldV', 'NP')

def measure(raw,rel,idx):
 import hashlib
 v=np.ascontiguousarray(raw[[0,21,1,4]])
 assert v.shape==(4,17100) and v.dtype==np.float32 and rel[idx]
 with (Path(__file__).resolve().parents[2]/'scored166.f32').open('ab') as f:
  assert f.write(v.tobytes())==v.nbytes
 return np.stack([np.frombuffer(hashlib.sha256(row.tobytes()).digest(),dtype=np.uint8) for row in v])
