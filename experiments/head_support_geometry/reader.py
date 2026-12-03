import torch
from value_reader import Reader as ValueReader
from support_geometry import scores,verify

class Reader(ValueReader):
    @torch.inference_mode()
    def score(self,pixels,text,check=False):
        values,errors=super().score(pixels,text)
        ids=values['head_ids'];spatial=scores(ids)
        if check:errors['kruskal_and_head_order']=verify(ids)
        mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        rgb=(pixels*std+mean).clamp(0,1)
        ink=(1-rgb.mean(1)).reshape(len(pixels),7,32,7,32).mean((2,4)).flatten(1)
        ink_support=ink[:,None].expand(-1,len(text),-1).gather(2,ids).double().mean(-1)
        result=dict(native=values['native'],logits=values['logits'],head_ids=ids,
            ink_support=ink_support,**spatial)
        return result,errors
