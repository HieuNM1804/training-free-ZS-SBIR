"""Rebuild the two public token tables with the local CLIP BPE vocabulary."""

import gzip
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoder(bpe):
    # The 601 lowercase labels and the fixed templates are printable ASCII.
    # SOT/EOT and merge ids follow the OpenAI CLIP tokenizer.
    chars = [*range(33,127),*range(161,173),*range(174,256)]
    alphabet = list(map(chr, chars+[256+i for i in range(256-len(chars))]))
    merges = gzip.decompress(bpe.read_bytes()).decode().splitlines()[1:49152-256-2+1]
    pairs = [tuple(x.split()) for x in merges]
    ranks = {x:i for i,x in enumerate(pairs)}
    tokens = alphabet+[c+"</w>" for c in alphabet]+["".join(x) for x in pairs]
    vocab = {x:i for i,x in enumerate(tokens)}
    assert len(vocab)==49406
    def pieces(s):
        seq = list(s[:-1])+[s[-1]+"</w>"]
        while len(seq)>1:
            pair = min(zip(seq,seq[1:]),key=lambda x:ranks.get(x,float("inf")))
            if pair not in ranks:
                break
            out,i = [],0
            while i<len(seq):
                if tuple(seq[i:i+2])==pair:
                    out.append("".join(pair))
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return [vocab[x] for x in seq]
    def tokenize(s):
        assert s.isascii() and s.isprintable() and not regex.search(r"&[a-z#]",s)
        bits = regex.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sA-Za-z0-9]+",s.lower())
        return [49406]+[i for z in bits for i in pieces(z)]+[49407]
    return tokenize


def make():
    words = ROOT/"baselines/text601_k8_sum/words.json"
    labels = json.loads(words.read_bytes())
    assert len(labels)==601
    bpe = Path(find_spec("open_clip").origin).parent/"bpe_simple_vocab_16e6.txt.gz"
    encode = encoder(bpe)
    prompts = ("a drawing of a {}.","a photo of the {}.")
    data = [[encode(t.format(s)) for s in labels] for t in prompts]
    assert all(a[:5]==data[0][0][:5] and b[:5]==data[1][0][:5] and a[5:]==b[5:]
               for a,b in zip(*data,strict=True))
    assert all(len(s)>=8 and s[-1]==49407 for s in data[0])
    return dict(bpe=digest(bpe),words=digest(words),prompts=prompts,ids=data)


if __name__=="__main__":
    m = make()
    print(m["words"],m["bpe"],[r[0] for r in m["ids"]])
    dest = Path(__file__).with_name("tokens.json")
    dest.write_bytes((json.dumps(m,separators=(",",":"))+"\n").encode())
    print(digest(dest))
