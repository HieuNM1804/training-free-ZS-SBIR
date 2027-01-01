"""Final post-hoc purity intervention. Class labels only define diagnostic panels."""
from ce_reference import miss_mask,choose_score
from ce_transfer import grade_tokens,checked
from ce_read import *
from types import SimpleNamespace

NAMES=['0','25','50','75','100','natural']

def summarize(v,f,q,y,mask):
    _,cls=np.unique(y[mask],return_inverse=True)
    data=v[mask]
    out=dict(n=len(cls),fp=float(f[mask].mean()),qg=float(q[mask].mean()))
    for i,label in enumerate(NAMES):
        p,c=data[:,i].T
        out[label]=[float(p.mean()),float(c.mean()),
                    *[np.round(ci(p-u,cls)[:3],5).tolist() for u in (f[mask],c,q[mask])]]
    return out

def decisions(x,idx,m,L,Y):
    _,u=idx.choose(x,100)
    s=u@idx.H.T
    old=s.topk(200,1).indices
    counts=t.zeros(len(x),int(L.max())+1,device='cuda')
    counts.scatter_add_(1,L[old].long(),t.ones_like(old,dtype=t.float32))
    other=counts.scatter_(1,Y[:,None].long(),-1).argmax(1)
    sets=[s.masked_fill(L[None,:]!=cls[:,None],-t.inf).topk(m,1).indices for cls in (Y,other)]
    pos,neg=sets
    assert (L[pos]==Y[:,None]).all() and (L[neg]!=Y[:,None]).all()
    r=t.arange(len(x),device=x.device)
    real=[]
    center=[]
    for k in range(6):
        if k==5:support=old[:,:m]
        else:
            n=round(m*k/4)
            support=t.cat([pos[:,:n],neg[:,:m-n]],1)
            assert ((L[support]==Y[:,None]).sum(1)==n).all()
        assert support.size(1)==m
        real.append(x[r,choose_score(x,support,idx)])
        center.append(idx.H[support].mean(1))
    return t.stack(real,1),t.stack(center,1)

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    y=Y.cpu().numpy()
    a,b=np.array_split(np.random.default_rng(42).permutation(len(L)),2)
    base=json.loads(Path(f'ce_directmean_{j}.json').read_text())
    counts=json.loads(Path(f'ce_reference_{j}.json').read_text())
    for file,tag in [(f'ce_transfer_local{j}.npz','ce_transfer'),(f'ce_aprival{j}.npz','ce_rivaleval')]:
        checked(file,json.loads(Path(f'{tag}_{j}.json').read_text())['sha'])
    trans=np.load(f'ce_transfer_local{j}.npz')
    qg=np.load(f'ce_aprival{j}.npz')
    assert np.array_equal(y,qg['y']) and np.array_equal(y,trans['y'])
    scores=trans['x'][:,0,:]
    out={'fields':['patch','centroid','vs_fp','vs_centroid','vs_qg']}
    for r,(name,src,held) in enumerate([('ab',a,b),('ba',b,a)]):
        cap=counts[name]['m']
        assert np.array_equal(held,np.load(f'ce_paired_{name}{j}.npz')['ids'])
        gl=L[src]
        mask=miss_mask(Q,T,G,src,gl,Y)
        source=Index(m.G[src])
        dest=Index(m.G[held])
        center=SimpleNamespace(G=normalize(dest.G-source.mu,dim=1))
        parts=[]
        for i in range(0,len(V),96):
            x=V[i:i+96].cuda()
            lab=Y[i:i+len(x)]
            p,c=decisions(x,source,cap,gl,lab)
            patch=grade_tokens(p,dest,L[held],lab,j)
            qe=grade_tokens(c,center,L[held],lab,j)
            parts.append(t.stack([patch,qe],2).cpu())
        data=t.cat(parts).numpy().astype(float)
        assert data.shape==(len(y),6,2) and np.isfinite(data).all()
        f=scores[:,r,0];q=qg[name][:,0,0]
        result={'m':cap,'positive_counts':[round(cap*i/4) for i in range(5)]}
        for group,h in [('source',mask),('all',np.ones(len(y),dtype=bool))]:
            z=summarize(data,f,q,y,h)
            ref=base[name][group]
            assert z['n']==ref['n']
            for rate,key in [('0','wrong'),('100','true'),('natural','old')]:
                for col,tgt in enumerate(['patch','centroid']):
                    assert abs(z[rate][col]-ref[key][tgt])<.01
            result[group]=z
        out[name]=result
        print('checked',j,name,flush=True)
    save('ce_purity',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
