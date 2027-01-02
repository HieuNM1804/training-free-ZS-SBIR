"""Decode a short list of signed changes for interpretation only."""
import json,hashlib,importlib.util
from pathlib import Path


def tokenizer():
    path=Path(importlib.util.find_spec('clip').origin).parent
    sha=hashlib.sha256((path/'bpe_simple_vocab_16e6.txt.gz').read_bytes()).hexdigest()
    assert sha=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
    spec=importlib.util.spec_from_file_location('openai_bpe',path/'simple_tokenizer.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SimpleTokenizer()


if __name__=='__main__':
    tok=tokenizer()
    def read(entries):
        return ' '.join(f'{tok.decode([w]).strip()}({change:+.3f},{ap:.2f})' for w,change,ap in entries)
    for j in '12':
        path=Path(__file__).with_name('word_lottery_'+j+'.json')
        if not path.exists():continue
        for label,z in json.loads(path.read_bytes())['words'].items():
            print(j,label,read(z['positive']),'|',read(z['negative']))
