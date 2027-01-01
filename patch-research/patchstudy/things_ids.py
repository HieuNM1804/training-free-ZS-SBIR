"""Emit only token IDs to stdout for the notebook, without reading benchmark data."""
import csv,hashlib,importlib.util,io,json,pathlib,re,sys
import requests

SHA='3f05b6b748d1e1b685e15130d2487bff63f86e1f4da94a2a5d9e7dec073a48eb'
BPE='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'


def build():
    path=pathlib.Path(importlib.util.find_spec('clip').origin).parent
    assert hashlib.sha256((path/'bpe_simple_vocab_16e6.txt.gz').read_bytes()).hexdigest()==BPE
    spec=importlib.util.spec_from_file_location('openai_bpe',path/'simple_tokenizer.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok=module.SimpleTokenizer()
    res=requests.get('https://osf.io/download/um6a9/',timeout=45)
    res.raise_for_status()
    assert hashlib.sha256(res.content).hexdigest()==SHA
    rows=csv.DictReader(io.StringIO(res.content.decode('utf-8')),delimiter='\t')
    unique={}
    groups=[]
    skipped=0
    for row in rows:
        group=[]
        for j,w in enumerate([row['Word'],*row['WordNet Synonyms'].split(',')]):
            name=' '.join(w.strip().lower().replace('_',' ').split())
            if not re.fullmatch("[a-z]+(?:[ '-][a-z]+)*",name):
                assert j>0
                skipped+=1
                continue
            ids=(49406,*tok.encode('a drawing of a '+name+'.'),49407)
            assert ids[:5]==(49406,320,3610,539,320) and ids[-2:]==(269,49407) and len(ids)<=77
            k=unique.setdefault(ids,len(unique))
            if k not in group:group.append(k)
        assert group
        groups.append(group)
    assert len(groups)==1854
    return dict(source=SHA,bpe=BPE,tokens=list(unique),groups=groups,skipped=skipped)


if __name__=='__main__':
    raw=json.dumps(build(),separators=(',',':')).encode('ascii')
    sys.stdout.buffer.write(raw)
