import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from study import *
from pathlib import Path
print(Path.cwd(),D, names)
# Same bootstrap class multiplicities for both axes of the recurrence matrix and mAP.
X=L/L.sum(2,keepdims=True);Y=(W-H)/W.sum(2,keepdims=True)
sc=lambda i,j:n*(T@(X[i]@Y[j].T).ravel())
M={k:100*(1-(S@(cnt*L[j].sum(1)))/(S@cnt)) for j,k in enumerate(names)}
R={k:sc(j,j) for j,k in enumerate(names)}
for k in names:np.testing.assert_allclose(ci(R[k])['mean'],res['scaled'][k]['mean'])
post={}
def contrast(key,c):
 u=sum(t*R[k] for k,t in c.items());v=sum(t*M[k] for k,t in c.items());post[key]=dict(recurrence=ci(u),ap=ci(v));print(key,fmt(ci(u)),fmt(ci(v)))
contrast('Pfix-Qfix',dict(Pfix=1,Qfix=-1));contrast('FP-Qfix-Pfix+NP',dict(FP=1,Qfix=-1,Pfix=-1,NP=1))
for k in ('Qfix','Pfix','FP'):contrast(k+'-NP',{k:1,'NP':-1})
contrast('CLS_interaction',dict(XN=1,BN=-1,XF=-1,BF=1))
contrast('MLP_interaction',dict(FN=1,XN=-1,FF=-1,XF=1))
for k in ['AR','NP','Qfix','Pfix','FP']:
 i=names.index(k);f=names.index('NP');post[k+'_cross']=dict(change_l=ci(sc(i,f)-R['NP']),change_w=ci(sc(f,i)-R['NP']))
print('L,W',[(k,fmt(post[k+'_cross']['change_l']),fmt(post[k+'_cross']['change_w'])) for k in ['Qfix','Pfix','FP']])
o=D/'asymmetry_posthoc.json';buf=json.dumps(post,indent=2).encode();assert not o.exists() or o.read_bytes()==buf;o.write_bytes(buf)
print('class counts',cnt.tolist());print('P109',rd(old/'paired.json')['Pfix-Qfix']['ap']);print('drift',[(i['mode'],i['case']) for w in rd(old/'validation.json')['shards'] for i in w['drift']]);print('CPU test',[(k,fmt(res['scaled'][k])) for k in ['CLIP','FP','AR','NP','Pfix','Qfix']]);print((D/'plan.md').read_text('utf-8-sig')[-650:])
