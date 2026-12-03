"""Fixed two-factor oracle construction; every query retains its original sketch transport."""
import torch
from torch.nn.functional import normalize
from vector_query import vector_query

@torch.inference_mode()
def construct(q,photo,bank,base):
    logits=dict(sketch=normalize(q.double(),dim=-1)@bank['source'].double().T,
        photo=normalize(photo.double(),dim=-1)@bank['target'].double().T)
    supports={name:values.topk(8,-1).indices for name,values in logits.items()}
    queries={};selection={}
    for support,ids in supports.items():
        for weight in ['sketch','photo','uniform']:
            probabilities=torch.ones_like(ids,dtype=torch.float64)/8 if weight=='uniform' else (100*logits[weight].gather(1,ids)).softmax(-1)
            dense=torch.zeros(len(q),601,device=q.device,dtype=torch.float64).scatter_(1,ids,probabilities)
            name=support+'_support_'+weight+'_weight';queries[name]=vector_query(base,q,dense)
            selection[name]=dict(ids=ids.cpu(),probabilities=probabilities.cpu())
    intersection=(supports['sketch'][:,:,None]==supports['photo'][:,None,:]).sum((1,2)).cpu()
    mass=logits['photo'].mul(100).softmax(-1).gather(1,supports['sketch']).sum(-1).cpu()
    return queries,selection,dict(support_intersection=intersection,photo_probability_on_sketch_support=mass)
