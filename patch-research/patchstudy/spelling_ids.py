"""Local transformation of the OpenAI CLIP tokenizer. No images or labels read."""
from pathlib import Path
import ast,base64,gzip,hashlib,importlib.util,json
import numpy as np

SHA='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'


def ids():
    path=Path(importlib.util.find_spec('clip').origin).parent
    data=(path/'bpe_simple_vocab_16e6.txt.gz').read_bytes()
    assert hashlib.sha256(data).hexdigest()==SHA
    merges=gzip.decompress(data).decode().splitlines()
    spec=importlib.util.spec_from_file_location('openai_bpe',path/'simple_tokenizer.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok=module.SimpleTokenizer()
    mask=ast.literal_eval(next(st.value for st in ast.parse(Path(__file__).with_name('ce_bank.py').read_bytes()).body
                               if hasattr(st,'targets') and getattr(st.targets[0],'id',None)=='IDBITS'))
    ix=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(mask),np.uint8)))
    assert len(ix)==32875
    x=[]
    for i in ix.tolist():
        if i>=512:
            pair=[tok.encoder[c] for c in merges[i-511].split()]
            assert len(pair)==2 and all(k<i for k in pair)
        else:pair=[i]
        assert tok.decoder[i]==''.join(tok.decoder[k] for k in pair)
        assert tok.decoder[i].endswith('</w>')
        assert tok.decode([i]).encode()==tok.decode(pair).encode()
        x.append([i,*pair])
    return dict(rows=x,bpe=SHA)


if __name__=='__main__':
    print(json.dumps(ids(),separators=(',',':')))
