from archive235 import dataset
from collect235 import *
q,y,u,n,d=dataset();z=np.load(R/'measured.npz');good=np.array(token_ids())>=0
meta=json.loads((R/'done.json').read_text());assert meta['qsha']==sha('\n'.join(q).encode()) and (z['qy']==y).all()
assert meta['gallery']==json.loads((D.parent/'side-fp49-b1-z/0/summary.json').read_text())['gallery_rgb_sha256']
W=lambda k:np.random.default_rng(42).multinomial(k,np.full(k,1/k),size=10000)
A=W(25);B=W(23)
def ci(t,v=y,mask=None):
    if mask is None:mask=np.ones(25,bool)
    w=A if mask.all()else B
    g=np.bincount(v,weights=t)[mask];l=np.bincount(v)[mask];s=w@g/(w@l)
    return np.round([g.sum()/l.sum(),*np.quantile(s,[.025,.975]),np.sum(g>0)],5).tolist()
def gap(t):
    return np.round([t.mean(),*np.quantile(B@t/23,[.025,.975]),np.sum(t>0)],4).tolist()
J={};T={};H={}
for k,j in [('q',0),('p',1)]:
 v=z[k+'y'];h=np.unpackbits(z[k+'h'],axis=1).reshape(len(v),2,4,6).astype(bool);H[k]=h
 T[k]=np.stack([100*h[v==i,1].mean(0)for i in range(25)])[good];J[k]={'coverage':int(good[v].sum()),'literal':(100*h[good[v]].mean(0)).tolist()}
 for name,l,f in [('FP',j,0),('image_no_beta',j,3),('text_no_beta',j+2,2),('alternate_prompt',1-j,2),('CLS',j,4)]:
    J[k][name]=gap(T[k][:,l,f]-T[k][:,j,2]);
for a,b in [(0,1),(0,0),(1,1)]:J[str(a)+str(b)]=gap(T['p'][:,b,2]-T['q'][:,a,2])
if __name__=='__main__':
 print({k:{l:p for l,p in v.items()if l!='literal'}if type(v)==dict else v for k,v in J.items()});(R/'literal.json').write_text(json.dumps(J,indent=2))
