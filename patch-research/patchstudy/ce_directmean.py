"""Compare against direct retrieval from the same reference photos, post hoc."""
from ce_reference import miss_mask, choose_score
from ce_transfer import grade_tokens
from ce_read import *

def summarize(data,y,mask):
    _,cls=np.unique(y[mask],return_inverse=True)
    z=data[mask]
    rows={}
    for k,name in enumerate(['old','true','wrong']):
        x=z[:,k]
        rows[name]=dict(patch=float(x[:,0].mean()),centroid=float(x[:,1].mean()),
                        patch_minus_centroid=ci(x[:,0]-x[:,1],cls))
    return dict(n=len(z),**rows)

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    y=Y.cpu().numpy()
    a,b=np.array_split(np.random.default_rng(42).permutation(len(L)),2)
    ref=json.loads(Path(f'ce_reference_{j}.json').read_text())
    out={}
    for name,src,held in [('ab',a,b),('ba',b,a)]:
        old=ref[name]
        gl=L[src]
        cap=old['m']
        assert cap==min(200,int(t.bincount(gl.long()).min()))
        mask=miss_mask(Q,T,G,src,gl,Y)
        assert mask.sum()==old['source']['n']
        index=Index(m.G[src])
        dest=Index(m.G[held])
        H=normalize(dest.G-index.mu,dim=1)
        centroid=type('Photos',(),{'G':H})()
        parts=[]
        for i in range(0,len(Y),96):
            x=V[i:i+96].cuda()
            label=Y[i:i+len(x)]
            row=t.arange(len(x),device='cuda')
            _,u=index.choose(x,100)
            sim=u@index.H.T
            photos=sim.topk(200,1).indices
            classes=gl[photos].long()
            counts=t.zeros(len(x),int(gl.max())+1,device='cuda')
            counts.scatter_add_(1,classes,t.ones_like(classes,dtype=t.float32))
            counts.scatter_(1,label[:,None].long(),-1)
            wrong=counts.argmax(1)
            p=[];c=[]
            for kind in [None,label,wrong]:
                if kind is None:support=photos[:,:cap]
                else:support=sim.masked_fill(gl[None,:]!=kind[:,None],-t.inf).topk(cap,1).indices
                pick=choose_score(x,support,index)
                p.append(x[row,pick])
                c.append(index.H[support].mean(1))
            vp=grade_tokens(t.stack(p,1),dest,L[held],label,j)
            vc=grade_tokens(t.stack(c,1),centroid,L[held],label,j)
            parts.append(t.stack([vp,vc],2).cpu())
        data=t.cat(parts).numpy().astype(float)
        assert np.isfinite(data).all()
        result={}
        for k,flag in [('source',mask),('all',np.ones(len(y),dtype=bool))]:
            assert np.allclose(data[flag,:,0].mean(0),old[k]['averages'][1:4],rtol=0,atol=.01)
            result[k]=summarize(data,y,flag)
        out[name]=result
        print('checked',j,name,flush=True)
    save('ce_directmean',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
