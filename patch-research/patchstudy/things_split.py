"""Classify public strings only by BPE word boundaries, before reading images."""
from things_ids import build,BPE
import pathlib,gzip,hashlib,sys,json,importlib.util


def ends(bpe):
    lines=gzip.decompress(bpe).decode('utf8').splitlines()
    return [False]*256+[True]*256+[
        s.endswith('</w>') for s in lines[1:1+49152-256-2]]


if __name__=='__main__':
    p=pathlib.Path(importlib.util.find_spec('clip').origin).parent
    b=(p/'bpe_simple_vocab_16e6.txt.gz').read_bytes()
    assert hashlib.sha256(b).hexdigest()==BPE
    raw=build()
    assert hashlib.sha256(json.dumps(raw,separators=(',',':')).encode()).hexdigest()=='e1ffd9b63eb98a863e5a3c06fced2bad320a56208d6a55cbab9f8768d9b39009'
    flags=ends(b)
    # Independent decode to separate punctuation from true spaces in names.
    spec=importlib.util.spec_from_file_location('openai_bpe',p/'simple_tokenizer.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok=module.SimpleTokenizer()
    rows=[]
    for sentence in raw['tokens']:
        ids=sentence[5:-2]
        words=sum(flags[i] for i in ids)
        name=tok.decode(ids).strip()
        assert words==len(name.split())
        kind='single' if words==1 else ('punctuation' if '-' in name or "'" in name else 'phrase')
        rows.append(kind)
    sys.stdout.buffer.write(json.dumps(rows,separators=(',',':')).encode('ascii'))
