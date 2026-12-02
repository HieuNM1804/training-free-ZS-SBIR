"""Fixed public lexical support without target identities or a tagging model."""
import re,torch


def support(captions,words):
    lookup={}
    for i,word in enumerate(words):
        tokens=tuple(re.findall('[a-z0-9]+',word.lower()))
        assert tokens
        for phrase in [tokens,tokens[:-1]+(tokens[-1]+'s',)]:lookup.setdefault(phrase,[]).append(i)
    lengths=sorted({len(k) for k in lookup});matrix=torch.zeros(len(captions),len(words),dtype=torch.bool)
    for i,caption in enumerate(captions):
        tokens=re.findall('[a-z0-9]+',caption.lower());matches=set()
        for length in lengths:
            for j in range(len(tokens)-length+1):matches.update(lookup.get(tuple(tokens[j:j+length]),[]))
        if matches:matrix[i,list(matches)]=True
    return matrix
