"""Freeze the sketch oracle against FP before scoring photo patches. Run via send.py."""
from without_fp31 import *
import hashlib,json

class PatchRead(Readouts):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8: raise ValueError('one sketch only')
        a,v=self.read(self.stem(rgb[None]))
        return t.cat([self.message(self.pool(a,v)),self.message(v[0])]),a[0].mean(0)

def rank_metrics(raw,L,Y,cut,pk):
    s=((raw+1)*.5).clamp(t.finfo(raw.dtype).eps,1.)
    ix=s.argsort(dim=-1,descending=True,stable=True) if cut==0 else s.topk(cut,dim=-1).indices
    hit=L[ix].eq(Y[:,None,None]).float()
    cnt=hit.cumsum(-1)
    rank=t.arange(1,hit.shape[-1]+1,device=raw.device)
    ap=(hit*cnt/rank).sum(-1)*100/cnt[:,:,-1].clamp_min(1)
    return t.stack([ap,cnt[:,:,pk-1]*(100/pk)],dim=-1)

def photo_bank(m,g,G,split):
    h=hashlib.sha256(); n=0; err=0.
    P=t.empty((len(g),49,512),device='cuda')
    for raw in data.threaded_batches(Images(g),96,6,True):
        h.update(memoryview(raw.numpy()).cast('B'))
        a,v=m.read(m.stem(raw.cuda(non_blocking=True)))
        end=n+len(raw);P[n:end]=m.message(v)
        err=max(err,(m.message(m.pool(a,v))-G[:,n:end].T).abs().max().item())
        n=end
        if n%3072==0:log('photo',n)
    log('photo bank',n,h.hexdigest(),'FP check',err)
    assert n==len(g) and h.hexdigest()==C['coverage'][split][2] and err<1e-4
    assert (P.norm(dim=-1)-1).abs().amax().item()<1e-4
    return P

def match(vectors,P):
    # No class labels, photo FP, other sketches or sketch reselection here.
    z=vectors.flatten(0,1)
    parts=[(z@part.flatten(0,1).T).view(len(z),len(part),49).amax(-1) for part in P.split(2048)]
    return t.cat(parts,1).view(*vectors.shape[:2],len(P))

@t.inference_mode()
def run_split(m,j):
    split='sketchy_'+j
    names,g,gl,q,y=paths(split)
    cut,pk=(0,100) if j=='1' else (200,200)
    Y=y.cuda();L=gl.cuda();h=hashlib.sha256()
    file=Path('photo'+j+'.npy')
    assert hashlib.sha256(file.read_bytes()).hexdigest() in Path('gallery_fp.log').read_text()
    G=t.from_numpy(np.load(file)).cuda();assert G.shape==(512,len(g))
    log('selection',split,len(q),len(g))
    n=0; vectors=[]; stats=[]; ids=[]; ties=[]
    for vec,att in query_stream(m,q,h):
        end=n+len(vec); b=t.arange(len(vec),device='cuda')
        scores=rank_metrics(vec@G,L,Y[n:end],cut,pk)
        ap=scores[:,1:,0]; k=ap.argmax(1)
        ids.append(k.cpu());ties.append((ap==ap[b,k,None]).sum(1).cpu())
        # Keep the FP sketch only for a paired, label-free control.
        chosen=t.stack([k+1,t.zeros_like(k)],dim=1)
        vectors.append(vec[b[:,None],chosen]);stats.append(scores[b[:,None],chosen].cpu())
        n=end
        if n==32 or n%2048==0:log(split,'sketches',n)
    vecs=t.cat(vectors); before=t.cat(stats).numpy(); ix=t.cat(ids).numpy().astype('uint8'); nt=t.cat(ties).numpy().astype('uint8')
    avg=before[:,:,0].mean(0,dtype=float); log('frozen',split,n,avg,'ties',sum(nt>1),h.hexdigest())
    assert len(q)==n and abs(vecs.norm(dim=-1)-1).max()<1e-4
    assert np.allclose(avg,{'1':[83.16027,69.15898],'2':[85.97171,64.69151]}[j],atol=.01)
    key=hashlib.sha256(ix.tobytes()).hexdigest()
    np.savez_compressed('phmax_lock_'+j+'.npz',patch=ix,ties=nt,base=before,rgb=h.hexdigest(),sha=key)
    P=photo_bank(m,g,G,split)
    out=[];checks=[];matcherr=[];log('matching',split)
    for i in range(0,n,96):
        V=vecs[i:i+96]; raw=match(V,P); assert t.isfinite(raw).all()
        results=rank_metrics(raw,L,Y[i:i+len(V)],cut,pk).cpu();out.append(results)
        if i%960==0:
            subset=P[::97];exact=F.cosine_similarity(V[0,0][None,None,:],subset,dim=-1).amax(-1)
            matcherr.append((raw[0,0,::97]-exact).abs().max().item())
            check=metrics.evaluate_batch(list(zip(raw[0].cpu(),y[i].repeat(2))),gl,cut,pk)*100
            checks.append((results[0]-check).abs().numpy())
        if i%3072==0:log(split,'matched',i+len(V))
    after=t.cat(out).numpy(); errors=np.stack(checks)
    assert after.shape==before.shape and np.isfinite(after).all()
    assert hashlib.sha256(ix.tobytes()).hexdigest()==key and max(matcherr)<1e-5 and errors.mean()<.01
    dest=Path('phmax_result_'+j+'.npz')
    np.savez_compressed(dest,patch=ix,ties=nt,base=before,after=after,y=y.numpy(),classes=names,rgb=h.hexdigest(),sha=key,err=errors,matcherr=matcherr)
    log('RESULT',j,after.mean(0,dtype=float).tolist(),'errors',errors.mean(),max(matcherr),'sha256',hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':
    with t.inference_mode():
        m=PatchRead(load());log('GPU',t.cuda.get_device_name())
        for j in '12':run_split(m,j)
        log('DONE')
