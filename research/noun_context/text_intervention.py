"""Path intervention on noun states, with frozen text tower and offline BPE."""
import json,re
import torch
from tokenizers.models import BPE
from torch.nn.functional import normalize

class NounContext:
    def __init__(self,model,root):
        self.model=model
        vocab=json.loads((root/'vocab.json').read_text())
        merges=[tuple(x.split()) for x in (root/'merges.txt').read_text().splitlines()[1:] if x]
        self.bpe=BPE(vocab,merges,end_of_word_suffix='</w>')
        self.names=json.loads((root/'words.json').read_text())
        assert len(self.names)==601 and all(w.isascii() for w in self.names)

    def pieces(self,text):
        words=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower())
        return [t.id for word in words for t in self.bpe.tokenize(word)]

    def encode(self,fmt,donor=None,start=0):
        prefix,suffix=fmt.split('{}');begin=1+len(self.pieces(prefix))
        ids=torch.zeros(len(self.names),77,dtype=torch.long,device='cuda')
        mask=torch.zeros(77,len(self.names),1,dtype=torch.bool,device='cuda')
        for i,name in enumerate(self.names):
            seq=[49406]+self.pieces(fmt.format(name))+[49407]
            ids[i,:len(seq)]=torch.tensor(seq,device='cuda')
            mask[begin:begin+len(self.pieces(name)),i]=True
        self.last_mask=mask
        if donor is not None:assert torch.equal(mask,donor['mask'])
        states={};handles=[]
        def hook(layer):
            def run(mod,args,out):
                if donor is not None and layer>=start:
                    out=torch.where(mask,donor['states'][layer],out)
                states[layer]=out.detach().clone()
                return out
            return run
        for i,block in enumerate(self.model.transformer.resblocks):
            handles.append(block.register_forward_hook(hook(i)))
        try:features=normalize(self.model.encode_text(ids).float(),dim=1)
        finally:
            for h in handles:h.remove()
        return {'features':features,'states':states,'mask':mask}
