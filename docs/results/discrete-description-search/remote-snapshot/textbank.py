"""Frozen, offline encoding of discrete descriptions; no trainable inputs."""
import sys
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'waffle-sbir-prior-art'))
from prompts import OfflineTokenizer

class TextBank:
    def __init__(self,model,names):
        self.model=model;self.names=names;self.tokenize=OfflineTokenizer(P)
        self.cache={}

    def sentence(self,ids,role):
        prefix='a drawing of a ' if role=='drawing' else 'a photo of the '
        return prefix+', '.join(self.names[i] for i in ids)+'.'

    def get(self,sequences,role):
        keys=[(role,tuple(seq)) for seq in sequences]
        missing=sorted(set(k for k in keys if k not in self.cache))
        for start in range(0,len(missing),256):
            part=missing[start:start+256]
            tokens=self.tokenize([self.sentence(k[1],k[0]) for k in part]).cuda()
            features=normalize(self.model.encode_text(tokens).float(),dim=1).cpu()
            for key,feature in zip(part,features):self.cache[key]=feature
        return torch.stack([self.cache[key] for key in keys]).cuda()
