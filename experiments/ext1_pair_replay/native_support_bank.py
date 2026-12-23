"""Enumerate all lowercase ASCII single-word IDs that round-trip in CLIP."""
from importlib.util import find_spec
from pathlib import Path
import gzip, hashlib, re
import numpy as np
from experiments.fixed_prefix_routing.tokenize_bank import encoder

def build():
    path=Path(find_spec('open_clip').origin).parent/'bpe_simple_vocab_16e6.txt.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
    chars=[*range(33,127),*range(161,173),*range(174,256)]
    alphabet=list(map(chr,chars+[256+i for i in range(256-len(chars))]))
    merges=gzip.decompress(path.read_bytes()).decode().splitlines()[1:49152-256-2+1]
    symbols=alphabet+[c+'</w>' for c in alphabet]+[''.join(x.split()) for x in merges]
    assert len(symbols)==49406
    encode=encoder(path)
    ids=[k for k,w in enumerate(symbols) if re.fullmatch('[a-z]+</w>',w) and encode(w[:-4])==[49406,k,49407]]
    return np.asarray(ids,dtype=np.int32)
if __name__=='__main__':
    ids=build()
    file=Path(__file__).with_name('native_ids.npy')
    np.save(file,ids)
    print(len(ids),hashlib.sha256(file.read_bytes()).hexdigest())
