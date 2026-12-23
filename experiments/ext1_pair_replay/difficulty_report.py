from pathlib import Path
import hashlib, numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
def check(path,sha):
    f=d/path
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    return f
check('repeat_gain-plan.md','929c5703ecdb086cdb9615c66d38c20e70be7bef610d4a200d6560999588ac91')
z=np.load(check('../ext1-visual-error-audit/results/zero.npz','bb898f2417ad7ce4c6280feb3076d4a5fe6ccbe8a32eaca40ef6af22d0f639e1'))
y=z['class_id'];src=z['source_id'];s,ii,idx,n=np.unique(src,return_index=True,return_inverse=True,return_counts=True);k=y[ii];assert np.array_equal(k[idx],y)
A,e,g=np.load(check('root_rank.npz','4002654201a1dd71bcba2ef414023d53851d7990070f3696ad32a00cc2cb2d41'))['x'][:,:,0].astype(float).T
m,a=np.load(check('route_rank.npz','d888676dee67da1d2608707a1bdcdcefa7b874005ed47417d938d6e47a5aac61'))['x'][[1,4],:,0].astype(float)
assert abs(a-z['ap_p'][:,0]).max()<1e-6
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])

check('spectrum_gain-plan.md','5c9ec69dee2de56fde5b369c730ed4664f2c7861691886d37a338abda44cda41')
E=1-np.load(d/'root_rank.npz')['eig'][:,1]**2
assert (E>0).all() and (E<1).all()
check('difficulty-plan.md','9316b9345b3b83d9334e1f1c3722a1143af392980ce2430ed9aedd8c80f5fa18')
t=np.load(check('reciprocal.npz','91d92d78aff09d253370fd97482e06cdaf794ea2e0909572d206f55f8217504b'))['pairs']
i,j=t[:,:2].T;assert len(i)==35852 and np.array_equal(idx[i],idx[j]);u=idx[i]
v=np.stack([A-g,A,g,m,a,E]);delta=(v[:,i]-v[:,j])*np.sign(E[i]-E[j]);delta=np.vstack([delta,.5+.5*np.sign(delta[0])]);magnitude=abs(delta[3:5]).max(0);proxy=(m[i]+m[j]+a[i]+a[j])/4
assert np.allclose((delta[:6]+(-delta[:6]))/2,0)
def evaluate(mask,name):
    sid,gr,num=np.unique(u[mask],return_inverse=True,return_counts=True);cl=k[sid];C=np.unique(cl);print(name,mask.sum(),len(sid),len(C),'above .75',round(float((proxy[mask]>.75).mean()),4))
    if not len(C):return
    out=[]
    for x in delta:
        avg=np.bincount(gr,weights=x[mask])/num;b=np.bincount(cl,weights=avg)[C]/np.bincount(cl)[C]
        wt=W[:,C];take=wt.sum(1)>0;w=wt[take];out.append(100*(w@b)/w.sum(1))
    for label,t in zip(['A-g','A','g','m','a','E','sign'],out):print(label,*np.round([t[0],*np.quantile(t[1:],[.025,.975])],5))
    np.testing.assert_allclose(out[1]-out[2],out[0],atol=1e-10)
    if name=='all':assert round(out[0][0],5)==1.23394
for threshold in [1,.01,.005,.02]:evaluate(magnitude<=threshold,'all' if threshold==1 else threshold)
for l in range(4):evaluate((magnitude<=.01)&(np.minimum(3,(4*proxy).astype(int))==l),'bin '+str(l))
