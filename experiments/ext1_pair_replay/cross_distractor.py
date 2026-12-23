"""Ext-1 audit only. No frequency or label is used in gallery scores."""
from .head_pairs import io,freeze,torch,np
@torch.inference_mode()
def run():
 io.setup();Q=freeze.source('sketch')[0]['visual'].cuda();P=freeze.source('photo')[0]['visual'].cuda()
 b=np.load(io.OUT/'word_collision.npz');y,gl,qt,gt=[torch.from_numpy(b[k]).long() for k in ('y','gl','qt','gt')]
 def ranking(l):
    S=Q[l:l+64]@P.T
    return ((S.cpu()+1)*.5).clamp(torch.finfo(S.dtype).eps,1.).topk(len(gl),1).indices
 ids=[]
 for l in range(0,len(y),64):
    r=ranking(l);bad=gl[r]!=y[l:l+64,None];ids.append(r.gather(1,bad.long().argmax(1,keepdim=True))[:,0])
 j=torch.cat(ids);hit=torch.zeros((25,len(P)),dtype=torch.bool);hit[y,j]=True
 flag=hit.sum(0)[None,:]-hit.long()>0
 def control(key):
    groups=key.unique(return_inverse=True)[1];n=groups.bincount().double()
    return torch.stack([(groups.bincount(weights=v.double())/n)[groups] for v in flag])
 probs=[flag.double(),control(gl),control(gl*601+gt)];rows=[]
 for l in range(0,len(y),64):
    r=ranking(l);k=y[l:l+64];pos=(gl[r]==k[:,None]).double();w=pos/pos.sum(1,True)/torch.arange(1,len(gl)+1)
    loss=((1-pos)*w.flip(1).cumsum(1).flip(1)).scatter(1,r,((1-pos)*w.flip(1).cumsum(1).flip(1)))
    same=qt[l:l+64,None]==gt[None];i=torch.arange(len(k));jj=j[l:l+64];v=[loss.sum(1),loss[i,jj]]
    for g in probs:v.extend([g[k,jj],(loss*g[k]).sum(1),(loss*same*g[k]).sum(1)])
    rows.append(torch.stack(v,1));
 x=torch.cat(rows);print('means',x.mean(0),flush=True)
 np.savez_compressed(io.OUT/'cross_distractor.npz',j=j.numpy(),x=x.numpy(),code=io.sha(__file__),base=io.sha(io.OUT/'word_collision.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
