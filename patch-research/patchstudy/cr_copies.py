"""Post hoc duplicate diagnostic, original order and source strata unchanged."""
from cr_grade import read_rank,groups,interval
from cr_ballot import wait_for,file_hash,panels
from ce_diag import target
from selcore import *

def truncate(order,drop,k=100):
    # At most |drop| replacements are needed from a permutation.
    ids=order[...,:k+int(drop.sum())].astype(np.int32)
    n=ids.shape[:-1]
    ok=~drop[ids]
    keep=ok&(ok.cumsum(-1)<=k)
    assert np.all(keep.sum(-1)==k)
    return ids[keep].reshape(*n,k)

def summarize(d,mask,y):
    means=np.stack([d[:,0],d[:,1:4].mean(1),d[:,4],d[:,5:8].mean(1),d[:,8]],1)[mask]
    return dict(n=len(means),new_hits=means.mean(0).round(5).tolist(),
                vs_mix_fp=[interval(means[:,0]-means[:,i],y[mask]) for i in (1,4)])

def audit(j):
    meta=wait_for('cr_grade',j)
    prop=wait_for('cr_propose',j)
    rank=wait_for('cr_ballot',j)
    qg=wait_for('cr_qgrank',j)
    assert meta['sha']==file_hash(f'cr_local{j}.npz')
    z=np.load(f'cr_local{j}.npz')
    L,Y=target(j)
    y=Y.cpu().numpy()
    assert np.array_equal(y,z['y'])
    assert file_hash(f'photo{j}.npy')==prop['photos']
    G=np.load(f'photo{j}.npy').T
    tokens=[hashlib.sha256(x.tobytes()).digest() for x in G]
    parts=panels(len(L))
    out={'all':len(tokens),'distinct':len(set(tokens)),'columns':['real','mix','raw','raw_mix','fp']}
    for name,src,dest in [('ab','a','b'),('ba','b','a')]:
        a,b=parts[src][0],parts[dest][0]
        lookup={tokens[i] for i in a}
        dup=np.array([tokens[i] in lookup for i in b])
        truth=L.cpu().numpy()[b]
        mask=groups(z[src])
        panel={'excluded':int(dup.sum())}
        reference=read_rank(f'cr_qg_{dest}{j}.npy',qg[dest])
        for method in ['direct','center']:
            if method=='direct':
                order=read_rank(f'cr_order_{dest}{j}.npy',rank[dest]['sha'])
                ref=z[dest]
            else:
                order=read_rank(f'cr_out_{src}{j}.npy',rank[src]['held'])
                ref=z[name]
            values=[]
            for i in range(0,len(y),256):
                sl=slice(i,i+256)
                lab=y[sl]
                def gain(drop):
                    q=truncate(reference[sl,0],drop)
                    other=truncate(order[sl],drop)
                    rows=np.arange(len(lab))
                    used=np.zeros((len(lab),len(b)),dtype=bool)
                    used[rows[:,None],q]=True
                    fresh=~used[rows[:,None,None],other]
                    return (fresh&(truth[other]==lab[:,None,None])).sum(2)
                assert np.array_equal(gain(np.zeros_like(dup)),ref[sl,:9,3])
                values.append(gain(dup))
            d=np.concatenate(values)
            panel[method]={k:summarize(d,v,y) for k,v in mask.items()}
        out[name]=panel
    save('cr_copies',j,out)

if __name__=='__main__':
    init()
    for j in '12':audit(j)
    print('DONE')
