"""Pass 2, still no labels. Accumulate pair counts and commit complete ranks."""
from cr_propose import *
from torch.nn.functional import normalize

RULES=['excess','excess42','excess43','excess44','raw','raw42','raw43','raw44','fp']

def wait_for(tag,j,timeout=3600):
    path=Path(f'{tag}.log')
    for _ in range(timeout//5):
        s=path.read_text() if path.exists() else ''
        if 'Traceback' in s:raise RuntimeError(s[-350:])
        result=Path(f'{tag}_{j}.json')
        if result.name in s and result.is_file() and file_hash(result) in s:
            return json.loads(result.read_text())
        time.sleep(5)
    raise TimeoutError(tag)

def memfile(name,shape):
    assert not Path(name).exists() and shape[-1]<32768
    return np.lib.format.open_memmap(name,mode='w+',dtype='int16',shape=shape)

def vote_order(indices,g,perm):
    # Batch, original + three rotations, patches, nominations per patch.
    n,r,p,k=indices.shape
    assert p==49 and r==4
    flat=indices.flatten(2).long()
    ranks=t.arange(k,0,-1,device=indices.device,dtype=t.int32).repeat(p).expand(n,r,-1)
    def count(weight):
        v=t.zeros((n,r,g),device=indices.device,dtype=t.int32)
        return v.scatter_add_(2,flat,weight)
    v=count(t.ones_like(ranks))
    h=count(ranks)
    assert (v.sum(2)==p*k).all() and (v<=p).all()
    pairs=v*(v-1)//2
    excess=4*pairs-pairs.sum(1,keepdim=True,dtype=t.int32)
    assert (excess.sum(1)==0).all()
    # Exact integer lexicographic ordering, even if the leading term is negative.
    secondary=v*(p*k+1)+h
    primary=excess.to(t.int64)*((p+1)*(p*k+1))+secondary
    def sort(score):
        return perm[score[:,:,perm].argsort(dim=2,descending=True,stable=True)]
    return t.cat([sort(primary),sort(secondary)],1),v

def project(ranking,source,dest,k):
    mu=source.mean(0)
    H=normalize(source-mu,dim=1)
    D=normalize(dest-mu,dim=1)
    centers=t.stack([H[r].mean(1) for r in ranking[:,:,:k].unbind(1)],1)
    return (centers@D.T).argsort(dim=2,descending=True,stable=True)

@t.inference_mode()
def ballot(j):
    meta=wait_for('cr_propose',j)
    V,m=loadce(j)
    assert meta['tokens']==file_hash(f'ce_tokens{j}.npy') and meta['photos']==file_hash(f'photo{j}.npy')
    out={'rules':RULES}
    n=len(V)
    banks=panels(len(m.G))
    for key,(ids,k) in banks.items():
        src=f'cr_indices_{key}{j}.npy'
        assert file_hash(src)==meta[key]['sha']
        assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==meta[key]['ids']
        nominations=np.load(src,mmap_mode='r')
        photos=m.G[ids]
        fname=f'cr_order_{key}{j}.npy'
        rank=memfile(fname,(n,len(RULES),len(ids)))
        if key!='full':
            other=banks['b' if key=='a' else 'a'][0]
            assert not np.intersect1d(ids,other).size
            held=f'cr_out_{key}{j}.npy'
            out_rank=memfile(held,(n,len(RULES),len(other)))
        perm=t.as_tensor(tie_order(len(ids)),device='cuda')
        touched=t.zeros(4,device='cuda',dtype=t.int64)
        for i in range(0,n,128):
            sl=slice(i,i+128)
            nom=t.tensor(nominations[sl],device='cuda',dtype=t.long)
            order,v=vote_order(nom,len(ids),perm)
            fp=(V[sl,0].cuda()@photos.T).argsort(dim=1,descending=True,stable=True)
            order=t.cat([order,fp[:,None]],1)
            assert (order.sort(dim=2).values==t.arange(len(ids),device='cuda')).all()
            rank[sl]=order.short().cpu().numpy()
            touched+=(v.gather(2,order[:,:4,:k])>=2).sum((0,2))
            if key!='full':
                held_order=project(order,photos,m.G[other],k)
                out_rank[sl]=held_order.short().cpu().numpy()
        rank.flush()
        out[key]=dict(sha=file_hash(fname),shared_frac=(touched.double()/(n*k)).tolist())
        if key!='full':
            out_rank.flush()
            out[key]['held']=file_hash(held)
        print('frozen',j,key,flush=True)
    save('cr_ballot',j,out)

if __name__=='__main__':
    init()
    for j in '12':ballot(j)
    print('DONE')
