from pathlib import Path
import os
from .role_b1inverse import source,pv,io,t,np,nt,normalize
from . import role_writebind as wb

@t.inference_mode()
def run(tag):
    reader=wb.setup();ref,c=nt.cached();v=reader.visual
    path=io.META/'trace601_q.pt';old=np.load(io.OUT/'role_b1trace.npz');assert old['states']==io.sha(path)
    states=t.load(path,mmap=True,weights_only=True)[:,16:25].cuda().double();x=states[:,-1];ln=v.ln_post
    D=t.cat([states[:,:1],states[:,1:]-states[:,:-1]],1)
    h=(D-D.mean(-1,True))*ln.weight.double()/(x.var(1,unbiased=False,keepdim=True)[:,None]+ln.eps).sqrt()
    h[:,0]+=ln.bias.double();h=h@v.proj.double()
    err=(normalize(h.sum(1),dim=1)-c['q'].cuda()).abs().max();print('CLS',err);assert err<1e-5
    k='B' if tag=='role_bvotecontrol' else 'N'
    if k=='B':
        m=pv.rebuild(*c['W']);Q=source(m,c['q'].cuda()).softmax(1)
        for basis in (m.domain,m.common):h=h-(h@basis)@basis.T
        h=(h@m.input_basis)*m.input_scale;T=m.atoms;beta=30
    else:
        T=c['N'][0].cuda();Q=t.cat([(100*(q.cuda()@T.T)).softmax(1) for q in c['q'].split(512)]);beta=100
    ranks=t.empty_like(Q,dtype=t.int32);top,second=Q.topk(2,1).indices.T;own=[];chg=[]
    for start in range(0,len(Q),64):
        sl=slice(start,start+64);score=h[sl,1::2]@T.double().T
        rank=score.argsort(dim=2,descending=True,stable=True).argsort(dim=2).sum(1)
        ranks[sl]=rank.int();i=t.arange(len(rank),device='cuda');a=top[sl];b=second[sl]
        own.append(t.stack([t.sign(score[i,:,a]-score[i,:,b]).sum(1),rank[i,b]-rank[i,a]],1).cpu())
        ix=Q[sl].argsort(dim=1,descending=True,stable=True)
        chg.append((ix[i,rank.gather(1,ix).argmin(1)]!=a).cpu())
    own=t.cat(own).numpy();chg=t.cat(chg).numpy();print('own',own.shape,chg.mean(),flush=True)
    h=h*(beta/h.sum(1).norm(dim=1)[:,None,None]);file=io.OUT/(tag[:-11]+'exchangemass.npz');b=np.load(file)
    a,j=t.from_numpy(np.stack([b['a'],b['b']])).cuda();rev=Q[a,top[a]]>Q[j,top[j]]
    u,v=t.where(rev,j,a),t.where(rev,a,j);rows=[]
    for l,r in zip(u.split(256),v.split(256)):
        i=top[l];o=top[r];q=Q[l];d=(q-Q[l,o,None]).abs();m=t.arange(len(l),device='cuda');d[m,i]=t.inf;d[m,o]=t.inf
        w=t.where(i==o,i,d.argmin(1));gap=(h[l]*(T[o].double()-T[w].double())[:,None]).sum(2)
        rows.append(t.cat([q[m,i,None],q[m,o,None],q[m,w,None],(ranks[l,w]-ranks[l,o])[:,None],t.sign(gap[:,1::2]).sum(1,True)],1).cpu())
    z=t.cat(rows).numpy();print(z.shape)
    np.savez_compressed(io.OUT/(tag+'.npz'),data=z,own=own,chg=chg,err=err.item(),code=io.sha(__file__),ref=io.sha(file),dev=os.environ['CUDA_VISIBLE_DEVICES'],ck=io.visual.CHECKPOINT_SHA,states=old['states'])
if __name__=='__main__':run(Path(__file__).stem)
