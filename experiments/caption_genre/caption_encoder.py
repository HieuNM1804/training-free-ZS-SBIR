"""Official CLIP text tokenization, including byte encoding and Unicode cleanup."""
from pathlib import Path
import hashlib,sys,torch
from torch.nn.functional import normalize
HERE=Path(__file__).resolve().parent
for wheel in sorted(HERE.glob('*.whl')):sys.path.insert(0,str(wheel))
from official_tokenizer import SimpleTokenizer


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class CaptionEncoder:
    def __init__(self,model):
        self.model=model;self.tokenizer=SimpleTokenizer(str(HERE/'bpe_simple_vocab_16e6.txt.gz'))
        assert len(self.tokenizer.encoder)==49408
        self.truncated=0

    def tokens(self,texts):
        ids=torch.zeros(len(texts),77,dtype=torch.long)
        for i,text in enumerate(texts):
            encoded=self.tokenizer.encode(text);self.truncated+=len(encoded)>75
            row=[49406]+encoded[:75]+[49407];ids[i,:len(row)]=torch.tensor(row)
        return ids

    @torch.inference_mode()
    def encode(self,texts,batch_size=128):
        result=[]
        for lo in range(0,len(texts),batch_size):
            value=normalize(self.model.encode_text(self.tokens(texts[lo:lo+batch_size]).cuda()).float(),dim=-1)
            result.append(value.cpu())
            if len(texts)>1000 and lo%8192==0:print('ENCODE_CAPTIONS',lo,len(texts),flush=True)
        return torch.cat(result)
