"""Read the published Nelson et al. USF cue counts in memory. No target data."""
from pathlib import Path
import ast,base64,csv,hashlib,io,zipfile,requests,json
import numpy as np

URL='https://networks.skewed.de/net/word_assoc_usf/files/word_assoc_usf.csv.zip'
SHA={'nodes':'4fd9a13c7f8fe3db695ad37ce2895fef800383eda9ae23bd275317e01639d8c9',
     'edges':'80bc07d6593474b540eb0a3b8dfd8aa85bd70f2d6f05e0df9b9bb71b93b33c0d'}


def dictionary():
    from word_lottery_terms import tokenizer
    tok=tokenizer()
    entries=ast.parse(Path(__file__).with_name('ce_bank.py').read_bytes()).body
    bits=ast.literal_eval(next(e.value for e in entries if hasattr(e,'targets') and
                          getattr(e.targets[0],'id',None)=='IDBITS'))
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(bits),np.uint8)))
    assert len(ids)==32875
    terms={tok.decode([int(t)]).strip().lower():i for i,t in enumerate(ids)}
    assert len(terms)==len(ids)
    return json.dumps(terms,sort_keys=True,separators=(',',':')).encode()


def source():
    local=Path(__file__).with_name('usf_dictionary.dat')
    vocabulary=local.read_bytes() if local.exists() else dictionary()
    terms=json.loads(vocabulary)
    r=requests.get(URL,timeout=45)
    r.raise_for_status()
    z=zipfile.ZipFile(io.BytesIO(r.content))
    def read(key):
        b=z.read(key+'.csv')
        assert hashlib.sha256(b).hexdigest()==SHA[key]
        return list(csv.reader(io.StringIO(b.decode('utf8'))))[1:]
    names={i:terms.get(name.strip().lower()) for i,name,*_ in read('nodes')}
    links=read('edges')
    assert len(names)==10617 and len(links)==72176
    pairs=[]
    for i,j,n,w,*_ in links:
        a,b=names[i],names[j]
        if a is None or b is None or a==b:continue
        assert 0<int(w)<=int(n)
        pairs.append((a,b,int(w),int(n)))
    table=np.array(sorted(pairs),dtype='<u2')
    assert len(np.unique(table[:,:2],axis=0))==len(table)
    return table.tobytes()


if __name__=='__main__':
    a=source()
    h=hashlib.sha256(a).hexdigest()
    print(len(a),h)
    assert h=='ca74e1ee8334da4cedbdf4f0e567204a03c588a78d1b1e239e4bd14737f6f516'
    p=Path(__file__).with_name('usf_counts.bin')
    assert not p.exists() or p.read_bytes()==a
    if not p.exists():p.write_bytes(a)
    print('DONE')
