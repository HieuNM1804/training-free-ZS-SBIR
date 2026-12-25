"""Fixed prefix of 13800 queries. No inferred values for missing queries."""
from report import *
N=13800
old=D.parent/'P194';v=read(old/'validation.json');c=read(D/'segments/0/00100.json');m=c['modes'];assert list(MODES)==m
names=['ap_all','class_ids','path_data','hits200','pair_changes','sketches','joint','tail']
def fetch(base):
    out={};seen=np.zeros(len(IDS),bool)
    for i in range(2):
        root=base/'segments'/str(i);new=base==D
        if new:
            p=D/f'proof/{i}/partial/image/full';assert p.exists()
        for k in range(69 if new else 71):
            n=min((k+1)*100,len(IDS[i::2]));f=root/f'{n:05d}.npz';r=read(f.with_suffix('.json'))
            if new:
                validate(i,n,r,f.read_bytes());assert r['modes']==m
                assert all(sha((p/(t+'.json')).read_bytes())==r[t+'_sha']for t in ('run','audit'))
            else:assert sha(f.read_bytes())==v['shards'][i]['segments'][k]==r['sha']
            sl=np.arange(r['start'],n)*2+i;assert not seen[sl].any();seen[sl]=True
            with np.load(f)as z:
                for key in names:
                    a=z[key]
                    if key not in out:out[key]=np.empty((N if new else len(IDS),*a.shape[1:]),IDS.dtype if key=='sketches' else a.dtype)
                    out[key][sl]=a
    assert np.array_equal(np.flatnonzero(seen),np.arange(N if new else len(IDS))) and np.array_equal(out['sketches'],IDS[seen]);return out
z=fetch(D);b=fetch(old);assert np.array_equal(z['class_ids'],b['class_ids'][:N]);assert np.array_equal(z['ap_all'][:,:5],b['ap_all'][:N,:5]);print('checked',N)

import bound,promote,audit_credit
f=D.parent/'P184/group.npy';assert sha(f.read_bytes())=='91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0'
g=np.load(f);assert g.sum()==2291 and (b['ap_all'][g,4]<.50).all()
bs=Bootstrap(z['class_ids']);a=z['ap_all'].astype(float)*100;h=z['path_data'];p=h[:,7];other=100*p[:,:,5];auc=100*p[:,:,2]
assert np.max(abs(h[:,3:5].sum(1)-h[:,0]))<1e-8
out=dict(verified=N,missing=len(IDS)-N,missing_hard=int(g[N:].sum()),missing_counts=np.bincount(b['class_ids'][N:]),verified_counts=bs.weight,source_audit=audit_credit.full(z),k_bound_P194=bound.compute(b),promotion_P194=promote.audit(b),rows={},paired={})
for i,k in enumerate(m):
 lo=a[:,i].sum()/len(IDS);hi=lo+100*(len(IDS)-N)/len(IDS);out['rows'][k]=dict(ap=bs.ci(bs.total(a[:,i])),bounds=[lo,hi]);print(k,round(a[:,i].mean(),3),round(hi,3))
for key,sub in [('all',np.ones(N,bool)),('hard',g[:N])]:
 rr=out['paired'][key]={}
 for i,j in [(6,5),(6,13),(6,11),(6,4)]:
  row=rr[m[i]+'-'+m[j]]={}
  for l,arr in dict(ap=a,source=auc,other=other,hits=z['hits200'].astype(float),fix=100*h[:,3,:,1]).items():
   row[l]=bs.ci(bs.total((arr[:,i]-arr[:,j])*sub),bs.total(h[:,3,0,0]*sub if l=='fix' else sub.astype(float)))
  print(key,m[j],[[round(w,3)for w in [x['mean'],*x['ci95']]]for x in row.values()])
print(out['missing_counts'],out['missing_hard'],out['source_audit']['max_error']);write('partial_bands.json',out)
