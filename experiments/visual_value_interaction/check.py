from pathlib import Path
import json,hashlib,numpy as np
r=Path('ket-qua/anh-anh/P159');d=r.parent/'P158';q=[];y=[];digest=[];values=[]
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,modes):
    h=read(p);buf=p.with_suffix('.npz');assert sha(buf)==h['sha'];digest.append(h['sha']);ii=[h['modes'].index(k)for k in modes]
    with np.load(buf)as z:
        size=z['joint'].astype(float).sum((1,2,3));t=z['pair_changes'][:,np.array(ii)-1,:2].astype(float);auc=100*(t[:,:,0]-t[:,:,1])/size[:,None]
        a=np.stack([100*z['ap_all'][:,ii].astype(float),100*z['ap1001_end'][:,ii].astype(float),z['hits200'][:,ii],auc,z['path_data'][:,5,ii,0],100*z['path_data'][:,7,ii,2]],2)
        return z['sketches'],z['class_ids'],a
for f in sorted((d/'segments').glob('*/*.json')):
    keys,c,a=load(f,['B10','VP','VQ','VV','A11','FP','Photo','Sketch','Both'])
    for parent,names,idx in [('P147',['B10','A11','BA','AB'],[0,4]),('P151',['B10','C001','A11'],[0,3,4])]:
        k,g,z=load(d.parent/parent/f.relative_to(d),names)
        np.testing.assert_array_equal(keys,k);np.testing.assert_array_equal(c,g)
        np.testing.assert_array_equal(a[:,idx],z[:,:len(idx)])
        if parent=='P147':full=z[:,2:]
    values.append(np.concatenate([a,full],1));q.extend(keys);y.extend(c)
print('verified',len(values),len(q));assert len(set(q))==len(q)==14179 and len(values)==142
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
weights=np.bincount(y);assert len(weights)==25 and weights.min()>0
def ci(x):
 a=np.bincount(y,weights=x);z=(B@a)/(B@weights);v=(a.sum()-a)/(len(q)-weights)
 return [float(a.sum()/len(q)),*np.quantile(z,[.025,.975]).tolist(),int((a>0).sum()),float(v.min()),float(v.max())]
v=np.concatenate(values);assert np.isfinite(v).all()
res={}
for j,name in enumerate(('AP','tail','hits','aucKD','cos','source')):
 a,b,c,e,y11,fp,ph,sk,both,ba,ab=v[:,:,j].T
 h=e-b-c+a
 out=res[name]={'photo':ci(b-a),'sketch':ci(c-a),'joint':ci(e-a),'I':ci(h),'keyP':ci(ba-b),'keyQ':ci(ab-c),'fullI':ci(y11-ba-ab+a),'methodI':ci(both-ph-sk+fp)}
 print(name, {k:np.round(u[:3],6).tolist()for k,u in out.items()})
assert abs(res['AP']['joint'][0]+2.9648)<.0001
summary={'digest':hashlib.sha256(''.join(digest).encode()).hexdigest(),'H1':res['cos']['I'][1]>0,'H2':all(res[t]['I'][1]>0 for t in ('AP','hits','aucKD')),'H3':res['AP']['joint'][0]>=0,'effects':res}
(r/'decision.json').write_bytes((json.dumps(summary,indent=2)+'\n').encode())
