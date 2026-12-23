"""Post-scoring analysis of fixed balanced omissions on Ext-1."""
from pathlib import Path
from hashlib import sha256
import contextlib,io,json,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from experiments.ext1_pair_replay.role_orderbreadth_report import d,all_native,ids,symbols,names,full,n
p=Path(__file__).resolve()
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_wordfold.npz');r=np.load(d/'role_spectrum.npz')
assert sha(d/'role_wordfold-plan.md')=='5e5636974b740ecf216cf45fa580d540f3f2402d8abe0b02179053ec7e68f25d'
for k,v in [('code','role_wordfold'),('spec','role_spectrum'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
for k in ('ref','ev','ck','n'):np.testing.assert_array_equal(f[k],r[k])
rng=np.random.default_rng(42);b=np.r_[rng.permutation(601)%8,rng.permutation(32520)%8]
np.testing.assert_array_equal(b,f['ids']);assert f['err']<1e-6
bank=d.parents[2]/'baselines/text601_k8_sum/words.json'
assert sha(bank)=='040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3'
old=json.loads(bank.read_bytes());known=set(old)
vocab=old+[x for x in [symbols[i][:-4] for i in np.load(ids)] if x not in known]
assert len(vocab)==len(set(vocab))==len(b)
idx=np.where(full)[0];assert len(idx)==24
panel=np.array([b[vocab.index(names[j])] for j in idx])
z=f['sums'].reshape(2,9,25,4);np.testing.assert_allclose(z[:,0],r['sums'][[3,7]],atol=1.e-6,rtol=0)
X=100*z[:,:,:,[0,2]]
print(f['gpu'],sha(d/'role_wordfold.npz'),f['err']);print('matches per panel',np.bincount(panel,minlength=8))
print('all queries, endpoints, depth all and 200',X.sum(2)/n.sum())
a=X[:,1+panel,idx];c=(X[:,1:,idx].sum(1)-a)/7
w=np.random.default_rng(42).multinomial(24,np.full(24,1/24),5000)
def show(k,y):
    lo,hi=np.quantile((w@y)/(w@n[idx])[:,None],[.025,.975],axis=0)
    print(k,' '.join('%+.5f [%.5f,%.5f] %d'%t for t in zip(y.sum(0)/n[idx].sum(),lo,hi,(y>0).sum(0))))
show('name panel omitted',a[1]);show('other omitted',c[1]);show('AP loss',c[1]-a[1]);show('order name out',a[1]-a[0]);show('order other out',c[1]-c[0]);show('effect loss',c[1]-c[0]-a[1]+a[0]);print('unmatched order effect', (X[1,1:]-X[0,1:]).mean(0)[~full]/n[~full,None])

# Drop an entire panel and all the classes assigned to it from the summary.
# Retain all 17,100 photos and original rankings in each remaining experiment.
check=[]
for skip in range(8):
    use=panel!=skip
    ii=idx[use];aa=a[:,use];ss=X[:,1:,ii].sum(1)-X[:,skip+1,ii]
    cc=(ss-aa)/6
    by_loop=np.stack([np.delete(X[:,1:,j],[k,skip],axis=1).mean(1) for j,k in zip(ii,panel[use])],axis=1)
    np.testing.assert_allclose(cc,by_loop,rtol=1e-12,atol=1e-9)
    vals=np.stack([cc[1]-aa[1],aa[1]-aa[0],cc[1]-cc[0]-aa[1]+aa[0]])
    check.append(vals.sum(1)/n[ii].sum())
    print('leave-panel',skip,len(ii),n[ii].sum(),check[-1].round(5).flatten())
print('range loss / order name-out / change',np.stack([np.min(check,axis=0),np.max(check,axis=0)]).round(5))
print('equi-class',np.stack([(t/n[idx,None]).mean(0) for t in [c[1]-a[1],a[1]-a[0],c[1]-c[0]-a[1]+a[0]]]).round(5))
tr=(X[1,1:]-X[0,1:]).sum(1)/n.sum()
print('unconditional order range',np.stack([tr.min(0),tr.max(0)]).round(5))
print('queries',n[idx].sum(),'count outside',n[~full].sum())
