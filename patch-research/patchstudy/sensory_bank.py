"""Map Lynott et al. Lancaster Sensorimotor Norms (CC BY 4.0, OSF 48wsc).
Only mean sight, touch and hearing strengths. No images or target annotations.
"""
from spelling_ids import SHA
from pathlib import Path
import ast,base64,hashlib,importlib.util,csv,requests
import numpy as np

URL='https://osf.io/download/48wsc/'
DIGEST='445d363fb1f9f3e50b86d88e2f46cdc9a22b5dd8a713ce4e7be2a773d57f43c5'


def source():
    path=Path(importlib.util.find_spec('clip').origin).parent
    assert hashlib.sha256((path/'bpe_simple_vocab_16e6.txt.gz').read_bytes()).hexdigest()==SHA
    spec=importlib.util.spec_from_file_location('openai_bpe',path/'simple_tokenizer.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok=module.SimpleTokenizer()
    mask=ast.literal_eval(next(st.value for st in ast.parse(Path(__file__).with_name('ce_bank.py').read_bytes()).body
                               if hasattr(st,'targets') and getattr(st.targets[0],'id',None)=='IDBITS'))
    ix=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(mask),np.uint8)))
    assert len(ix)==32875
    r=requests.get(URL,timeout=60)
    r.raise_for_status()
    assert hashlib.sha256(r.content).hexdigest()==DIGEST
    lut={}
    for row in csv.DictReader(r.content.decode('utf-8-sig').splitlines()):
        name=row['Word'].strip().upper()
        assert name not in lut
        lut[name]=[float(row[a+'.mean']) for a in ('Visual','Haptic','Auditory')]
    assert len(lut)==39707
    rows=[(i,*lut.get(tok.decode([i]).strip().upper(),[-1]*3)) for i in ix.tolist()]
    result=np.asarray(rows,dtype='<f8')
    x=result[:,1:]
    assert np.all(np.all(x==-1,1)|np.all((0<=x)&(x<=5),1))
    return result.tobytes()


if __name__=='__main__':
    b=source()
    print(hashlib.sha256(b).hexdigest(),len(b))
