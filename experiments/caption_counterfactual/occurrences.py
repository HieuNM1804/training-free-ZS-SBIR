"""Exact public lexical occurrences; no tagger, synonym source or target names."""
import re


def erased(caption,word):
    caption=caption.lower()
    spans=list(re.finditer('[a-z0-9]+',caption))
    tokens=[m.group() for m in spans]
    noun=tuple(re.findall('[a-z0-9]+',word.lower()))
    variants={noun,noun[:-1]+(noun[-1]+'s',)}
    remove=[]
    for i in range(len(tokens)-len(noun)+1):
        if tuple(tokens[i:i+len(noun)]) in variants:
            remove.append((spans[i].start(),spans[i+len(noun)-1].end()))
    assert remove,(caption,word)
    merged=[]
    for lo,hi in remove:
        if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    pieces=[];last=0
    for lo,hi in merged:
        pieces.append(caption[last:lo]);last=hi
    pieces.append(caption[last:])
    remainder=' '.join(' '.join(pieces).split())
    assert remainder!=caption
    return remainder,merged


def records(captions,words,support):
    output=[]
    for ci,wi in support.nonzero().tolist():
        remainder,spans=erased(captions[ci],words[wi])
        output.append(dict(caption=ci,word=wi,erased=remainder,spans=spans))
    return output
