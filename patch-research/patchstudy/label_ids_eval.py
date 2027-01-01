"""Only the evaluation code imports this file. No token is supplied to retrieval."""
import ast,base64,gzip,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from ce_bank import IDBITS


def lookup():
    f=Path(importlib.util.find_spec('clip').origin).parent/'bpe_simple_vocab_16e6.txt.gz'
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
    lines=gzip.decompress(f.read_bytes()).decode().splitlines()
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8)))
    words={lines[i-511].replace(' ','').replace('</w>',''):int(i) for i in ids if i>=512}
    data=Path(__file__).resolve().parents[1]/'ab_src'/'tf_sbir'/'data.py'
    d=ast.literal_eval(next(s.value for s in ast.parse(data.read_text(encoding='utf8')).body
        if hasattr(s,'targets') and getattr(s.targets[0],'id','')=='UNSEEN_CLASSES'))
    names=set(d['sketchy_1'])|set(d['sketchy_2'])
    return {k:words.get(k) for k in sorted(names)}


if __name__=='__main__':
    print(json.dumps(lookup(),indent=2))
