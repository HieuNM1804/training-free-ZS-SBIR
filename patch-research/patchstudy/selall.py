from selsupport import *

def loadall(j):
    for _ in range(100):
        s=Path('allpatch.log').read_text()
        if 'Traceback' in s: raise ValueError(s[-400:])
        if 'cached '+j in s:break
        time.sleep(4)
    path='allpatch'+j+'.npy'
    with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest() in s
    return t.from_numpy(np.load(path,mmap_mode='c')),inputs(j)[1]

@t.inference_mode()
def run(j):
    v,G=loadall(j);mu=G.mean(0);X=G-mu;H=t.nn.functional.normalize(X,dim=1);cov=X.T@X/(len(X)-1)
    cols=[];err=0
    for b in v.split(256):
        x=b.cuda();f=x[:,0];p=x[:,1:];ids=(p*f[:,None]).sum(-1).argsort(1,descending=True)
        ref=((f-mu)@G.T).topk(200,1).indices;u=H[ref].mean(1);tar=(u@H.T).topk(200,1).indices
        sd=((p@cov)*p).sum(-1).clamp_min(1e-12).sqrt();r=(p*X[tar].mean(1)[:,None]).sum(-1)/sd
        if len(cols)==0:
            raw=p[0]@G.T;err=(r[0]-(raw[:,tar[0]].mean(1)-raw.mean(1))/raw.std(1)).abs().max().item();assert err<1e-4
        pick=[ids[:,:k].gather(1,r.gather(1,ids[:,:k]).argmax(1,keepdim=True)) for k in [5,12,24,49]]
        cols.append(t.cat(pick,1).cpu()+1)
    ix=t.cat(cols).numpy();file='pair47_'+j+'.npz';assert digest(file) in Path('pair47.log').read_text();z=np.load(file);a=z['ap'].astype(float);p=z['pr'].astype(float);y=z['y'];q=np.arange(len(a));out={}
    for i,k in enumerate([5,12,24,49]):
        r=report(ix[:,i],a,p,y);r.pop('vs_near');r.update(vs12=ci(a[q,ix[:,i]]-a[q,ix[:,1]],y),err=err,change=float((ix[:,i]!=ix[:,1]).mean()));out[str(k)]=r
    save('selall',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
