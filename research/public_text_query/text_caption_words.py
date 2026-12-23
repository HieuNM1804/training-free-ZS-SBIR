"""One explicit caption per sketch, encoded by frozen CLIP without averaging."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextCaptionWords(TextEntropy):
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        from text_common import P
        bank=torch.load(P/'public-lexicon.pt',weights_only=True)
        self.names=[bank['words'][i] for i in self.subset.cpu().tolist()]
        self.encoder=encoder;self.caption_cache={}

    @torch.inference_mode()
    def captions(self,texts):
        missing=sorted(set(texts)-self.caption_cache.keys())
        for start in range(0,len(missing),128):
            batch=missing[start:start+128]
            encoded=self.encoder.encode(batch+['a photo of an object.']*(128-len(batch)))
            for text,vector in zip(batch,encoded):self.caption_cache[text]=vector
        return torch.stack([self.caption_cache[text] for text in texts]).double()

    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,atoms=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)
        ids=(q@atoms.T).topk(8,dim=-1).indices.cpu().tolist()
        _,basis,scale=self.output_geometry
        axes=self.target_axes[:,:2];result={}
        for count in [1,2,4,8]:
            texts=['a photo of '+' or '.join(self.names[i] for i in row[:count])+'.' for row in ids]
            text=self.captions(texts)
            text=normalize(text-(text@axes)@axes.T,dim=-1)
            text=normalize(((text@basis)*scale)@basis.T,dim=-1)
            result[f'captionwords_{count}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
