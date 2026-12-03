import hashlib
import torch
from torch.nn.functional import linear,normalize

def verify_donors(paired,sibling,chosen):
    pred=paired['selection']['native_dense_replay']['ids'][:,0].tolist()
    truth=paired['truth'].tolist();labels=paired['labels'].tolist();sources=paired['paired'].tolist();paths=paired['paths']
    eligible=[j for j in range(len(paths)) if truth[j]>=0 and pred[j]==truth[j]];expected=[]
    for source,good,bad in sibling['pairs'].tolist():
        same=[j for j in eligible if labels[j]==labels[bad] and sources[j]!=source]
        other=[j for j in eligible if labels[j]!=labels[bad] and truth[j]!=truth[bad]]
        if not same or not other:continue
        h=lambda j:hashlib.sha256((paths[bad]+'\0'+paths[j]).encode()).digest()
        classes=set(labels[j] for j in other)
        ordered=sorted(classes,key=lambda c:hashlib.sha256((paths[bad]+'\0class\0'+str(c)).encode()).digest())
        cross=sorted([j for j in other if labels[j]==ordered[0]],key=h)[0]
        expected.append([bad,good,sorted(same,key=h)[0],cross])
    assert expected==chosen.tolist()

@torch.inference_mode()
def feature(visual,recipient,donor):
    block=visual.transformer.resblocks[-1];n=recipient.shape[1]
    z=linear(block.ln_1(recipient),block.attn.in_proj_weight,block.attn.in_proj_bias)
    q,k,v=z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
    other=linear(block.ln_1(donor[1:]),block.attn.in_proj_weight[1536:],block.attn.in_proj_bias[1536:])
    other=other.reshape(49,n,12,64).permute(1,2,0,3)
    weights=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],k)/8).softmax(-1)
    response=torch.einsum('bhj,bhjd->bhd',weights,torch.cat([v[:,:,:1],other],2)).reshape(n,768)
    cls=recipient[0]+linear(response,block.attn.out_proj.weight,block.attn.out_proj.bias)
    cls=cls+block.mlp(block.ln_2(cls))
    return normalize(visual.ln_post(cls)@visual.proj,dim=-1)
