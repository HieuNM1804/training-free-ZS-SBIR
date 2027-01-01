"""Freeze per-position sensitivity and altered rankings before evaluation."""
from cr_ballot import tie_order,wait_for,file_hash
from cr_propose import lists,SEEDS
from ce_sphere import mix,match_norms
from ce_diag import loadce
from selcore import *
from torch.nn.functional import normalize

def distance(x,y):
    return 1-(normalize(x,dim=-1)*normalize(y,dim=-1)).sum(-1)

def paired(x,alter,gen):
    p=x[:,1:]
    a=(p*x[:,:1]).sum(2)
    col=[distance(p,alter[:,0]),a,distance(p,alter[:,1])]
    mixed=[]
    for generator in gen:
        z=t.randn(len(x),47,47,dtype=t.float64,generator=generator,device=x.device)
        _,O=mix(p,a,z)
        r,R,_=match_norms(p,a,O)
        assert (r.norm(dim=2)-p.norm(dim=2)).abs().max()<5e-6
        assert ((r*x[:,:1]).sum(2)-a).abs().max()<5e-6
        mixed.append(r)
        col.append(distance(r,R.float()@alter[:,0]))
    return t.stack(col,1),mixed

@t.inference_mode()
def scores(j):
    enc=wait_for('ink_encode',j)
    prop=wait_for('cr_propose',j)
    assert file_hash(f'ink_vec{j}.npy')==enc['vec']
    assert file_hash(f'ink_mass{j}.npy')==enc['mass']
    assert prop['tokens']==file_hash(f'ce_tokens{j}.npy') and prop['photos']==file_hash(f'photo{j}.npy')
    altered=np.load(f'ink_vec{j}.npy',mmap_mode='r')
    ink=np.load(f'ink_mass{j}.npy')
    V,m=loadce(j)
    assert len(V)==len(ink)==len(altered)
    gen=[t.Generator(device='cuda').manual_seed(i) for i in SEEDS]
    perm=t.as_tensor(tie_order(len(m.G)),device='cuda')
    photos=m.G[perm]
    base=np.load(f'cr_indices_full{j}.npy',mmap_mode='r')
    assert file_hash(f'cr_indices_full{j}.npy')==prop['full']['sha']
    data=[]
    n=len(V)
    path=Path(f'ink_candidates{j}.npy')
    assert not path.exists()
    mem=np.lib.format.open_memmap(path,mode='w+',dtype='int16',shape=(n,2,49,200))
    checks=0
    for i in range(0,n,96):
        sl=slice(i,i+96)
        x=V[sl].cuda()
        v=t.tensor(altered[sl],device='cuda')
        d,rot=paired(x,v,gen)
        assert t.isfinite(d).all()
        if i%1920==0:
            for h,r in enumerate([x[:,1:],*rot]):
                saved,_=lists(photos,r,200,perm)
                assert np.array_equal(saved.cpu().numpy(),base[sl,h])
                checks+=len(saved)*49
        rows=[]
        for h in range(2):
            ix,_=lists(photos,v[:,h],200,perm)
            rows.append(ix.short())
        mem[sl]=t.stack(rows,1).cpu().numpy()
        data.append(d.cpu())
        if i%1920==0:print('scored',j,i,n,flush=True)
    mem.flush()
    d=t.cat(data).numpy().astype(float)
    values=np.concatenate([d[:,:3],ink[:,None,:].astype(float),d[:,3:]],axis=1)
    assert values.shape==(n,7,49)
    top=np.where(ink[:,None,:]>0,values,-np.inf).argmax(2)
    fn=f'ink_frozen{j}.npz'
    np.savez_compressed(fn,values=values,top=top)
    save('ink_scores',j,dict(n=n,keys=['pixel','fp_cos','turn','ink','mix42','mix43','mix44'],
          frozen=file_hash(fn),proposals=file_hash(path),replayed_lists=checks,
          empty_sketch=int((ink.sum(1)==0).sum())))

if __name__=='__main__':
    init()
    for j in '12':scores(j)
    print('DONE')
