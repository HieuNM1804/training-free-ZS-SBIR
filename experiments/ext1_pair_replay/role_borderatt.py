from pathlib import Path
import os
from .role_b1inverse import metric,source,pv,io,t,np,nt,normalize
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
    k='B' if tag=='role_borderatt' else 'N'
    if k=='B':
        m=pv.rebuild(*c['W']);Q=source(m,c['q'].cuda()).softmax(1)
        for basis in (m.domain,m.common):h=h-(h@basis)@basis.T
        h=(h@m.input_basis)*m.input_scale;T=m.atoms;beta=30
    else:
        T=c['N'][0].cuda();Q=t.cat([(100*(q.cuda()@T.T)).softmax(1) for q in c['q'].split(512)]);beta=100
    G=c['g'].cuda() if k=='B' else t.cat([(100*(q.cuda()@c['N'][1].cuda().T)).softmax(1) for q in c['g'].split(512)])
    g=t.from_numpy(ref['g']);y=g[ref['s']];save={}
    for j in range(3):
        out=[];changed=[];dist=[]
        for i in range(0,len(Q),64):
            sl=slice(i,i+64);q=Q[sl];z=q
            if j:
                x=h[sl,j::2]@T.double().T
                rank=x.argsort(dim=2,descending=True,stable=True).argsort(dim=2).sum(1)
                values,orig=q.sort(dim=1,descending=True,stable=True)
                order=orig.gather(1,rank.gather(1,orig).argsort(dim=1,stable=True))
                z=t.zeros_like(q).scatter_(1,order,values)
                assert t.equal(z.gather(1,order),values)
            changed.append((z.argmax(1)!=q.argmax(1)).cpu());dist.append((.5*(z-q).abs().sum(1)).cpu())
            X=normalize(z@m.output_atoms,dim=1).float() if k=='B' else z
            if k=='B' and not j:X=pv.query(m,c['q'][sl].cuda(),601,30.)
            scores=(X@G.T).cpu();out.append(t.cat([metric.evaluate.batched_metrics(scores,y[sl],g,a,b) for a,b in [(0,100),(200,200)]],1))
        values=t.cat(out);print(k,j,values.double().mean(0),flush=True)
        save[str(j)]=values.numpy();save['move'+str(j)]=t.cat(dist).numpy();save['change'+str(j)]=t.cat(changed).numpy()
    np.savez_compressed(io.OUT/(tag+'.npz'),code=io.sha(__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ck=io.visual.CHECKPOINT_SHA,states=old['states'],**save)
if __name__=='__main__':run(Path(__file__).stem)
