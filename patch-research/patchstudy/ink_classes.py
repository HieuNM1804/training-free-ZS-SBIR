"""Attribute the observed AP gaps. No changes to source selections or the benchmark."""
from ink_transfer import choose,grade,paired_ci
from cr_ballot import panels,wait_for,file_hash
from ce_diag import loadce,target
from selcore import *

def detail(mask,y,selected,ap,pr):
    n=int(mask.sum())
    changed=mask&selected
    d=ap[:,0]-ap[:,1]
    e=pr[:,0]-pr[:,1]
    signal=pr>0
    missed=changed&(~signal.all(1))
    def both(z): return [int(z.sum()),round(float(d[z].sum()),5),int(e[z].sum())]
    return dict(n=n,selected=int(changed.sum()),ap=round(float(d[mask].mean()),6),
                pp100=round(float(e[mask].mean()),6),sum_ap=round(float(d[mask].sum()),5),
                wtl=[int((changed&k).sum()) for k in (d>0,d==0,d<0)],
                both=both(changed&~missed),only_white=both(changed&signal[:,0]&~signal[:,1]),
                only_drawn=both(changed&signal[:,1]&~signal[:,0]),neither=both(missed&~signal.any(1)))

@t.inference_mode()
def compute(j):
    prev=wait_for('ink_transfer',j)
    blank=wait_for('cr_blank',j)
    scores=wait_for('ink_scores',j)
    prop=wait_for('cr_propose',j)
    met=wait_for('cr_grade',j)
    for fname,h in [(f'ink_frozen{j}.npz',scores['frozen']),(f'cr_local{j}.npz',met['sha']),
                    (f'photo{j}.npy',prop['photos']),(f'ce_tokens{j}.npy',prop['tokens'])]:
        assert h==file_hash(fname)
    V,m=loadce(j)
    L,Y=target(j)
    ink=np.load(f'ink_frozen{j}.npz')['values'][:,3]>0
    z=np.load(f'cr_local{j}.npz')
    y=Y.cpu().numpy()
    assert np.array_equal(y,z['y'])
    names=blank['names']
    common=blank['full']['miss']['mode']
    assert common==blank['full']['miss']['white_class']
    mode=names.index(common)
    bank=panels(len(L))
    aps={}
    counts={}
    for name in ('a','b'):
        ids=bank[name][0]
        assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==prop[name]['ids']
        gallery,lab=m.G[ids],L[ids]
        buf=[];ps=[]
        for i in range(0,len(V),96):
            sl=slice(i,i+96)
            v=V[sl].cuda()
            buf.append(grade(v,gallery,lab,Y[sl],j).cpu())
            for a,tgt in zip(v.split(16),Y[sl].split(16)):
                ix=(a.flatten(0,1)@gallery.T).argsort(dim=1,descending=True,stable=True)[:,:100]
                hits=(lab[ix]==tgt.repeat_interleave(50)[:,None]).sum(1)
                ps.append(hits.reshape(-1,50).cpu())
            if i%4608==0:print('counts',j,name,i,flush=True)
        aps[name]=t.cat(buf).numpy().astype(float)[:,1:]
        counts[name]=t.cat(ps).numpy()[:,1:]
        if j=='2':assert np.array_equal(aps[name]>0,counts[name]>0)
    out=dict(common=common)
    for k,u in [('a','b'),('b','a')]:
        any_,nonwhite,w=choose(aps[k],ink)
        positions=np.stack([any_,nonwhite],1)
        rows=np.arange(len(y))[:,None]
        a=aps[u][rows,positions]
        p=counts[u][rows,positions]
        groups={}
        for tag,mask in [('all',y>=0),('source',(z[k][:,-2:,2]==0).all(1))]:
            base=prev[k+u]['primary'][tag]
            assert int(mask.sum())==base['n'] and int(w[mask].sum())==base['white']
            assert abs(a[mask,0].mean()-base['any'])<1e-6 and abs(a[mask,1].mean()-base['ink'])<1e-6
            def stats(h):return detail(h,y,w,a,p)
            full=stats(mask)
            assert full['wtl']==base['wins_ties_losses']
            classes={n:stats(mask&(y==i)) for i,n in enumerate(names) if (mask&(y==i)).any()}
            assert abs(sum(z0['sum_ap'] for z0 in classes.values())-full['sum_ap'])<.001
            keep=mask&(y!=mode)
            leave=stats(keep)
            leave['ci']=paired_ci(a[keep,0]-a[keep,1],y[keep])
            groups[tag]=dict(full=full,except_common=leave,classes=classes)
        out[k+u]=groups
    save('ink_classes',j,out)

if __name__=='__main__':
    init()
    for j in '12':compute(j)
    print('DONE')
