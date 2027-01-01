"""Test whether an independent CLIP readout can recognize patch rescues."""
from ce_read import *

def matrix(B,T,G):
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@post(B,T)
    M.square_()
    return M.div_(M.sum(1,keepdim=True))

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    mat=matrix(B,T,G)
    H=center(G)
    responses=[]
    for i in range(0,len(Q),128):
        b=slice(i,i+128)
        x=V[b].cuda()
        k,u=m.choose(x)
        p=x[t.arange(len(x)),k]
        a=(p@m.G.T).topk(200,1).indices
        s=(post(Q[b],T)@mat.T).topk(200,1).indices
        delta=H[a].mean(1)-H[s].mean(1)
        scores=[H[a].mean(1).norm(dim=1)-H[s].mean(1).norm(dim=1)]
        for feature in [A[b],Q[b],F[b]]:
            scores.append(((feature-G.mean(0))*delta).sum(1))
        responses.append(t.stack(scores,1).cpu())
    R=t.cat(responses).numpy()
    base=np.load(f'ce_apbase{j}.npz')
    power=np.load(f'ce_apagreement{j}.npz')['power'][:,0]
    gain=base['old'][:,0]-power
    out={'opportunity':float(np.maximum(gain,0).mean()),'risk':float(np.maximum(-gain,0).mean())}
    for name,val in zip(['density','native','natural','fp'],R.T):
        use=val>0
        got=gain*use
        out[name]={'switch':int(use.sum()),'map':float(power.mean()+got.mean()),'delta':ci(got,base['y']),
          'recovered':float(np.maximum(got,0).mean()),'damage':float(np.maximum(-got,0).mean()),
          'rescue_recall':float(use[gain>20].mean()),'harm_rate':float(use[gain<-20].mean())}
    save('ce_rescue',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
