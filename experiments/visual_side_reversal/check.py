from pathlib import Path
import json,hashlib,re,numpy as np
r=Path('ket-qua/anh-anh/P152');d=r.parent/'P148'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
seg=[];qs=[];labels=[];a=[];tail=[];cnt=[];size=[]
for f in sorted((d/'segments').glob('*/*.json')):
    m=json.loads(f.read_bytes());u=f.with_suffix('.npz');assert sha(u)==m['sha'];seg.append(m['sha'])
    ii=[m['modes'].index(k) for k in ('CLIP','ARq','ARp','QQq','QQp')];assert ii==[0,9,10,16,17]
    with np.load(u)as z:
        qs.extend(z['sketches'].tolist());labels.extend(z['class_ids'].tolist())
        ap=z['ap_all'].astype(float);a.append(ap[:,ii]);tail.append(z['ap1001_end'][:,ii].astype(float))
        np.testing.assert_allclose(ap,sum(z[k].astype(float)for k in ('ap1_100','ap101_200','ap201_1000','ap1001_end')),atol=3e-7)
        cnt.append(z['pair_changes'][:,[8,9,15,16],:2].astype(float))
        size.append(z['joint'].astype(float).sum((1,2,3)))
assert len(qs)==len(set(qs))==14179 and len(seg)==142
c=np.array(labels);assert np.array_equal(np.unique(c),np.arange(25))
src=[str(i)+'/'+re.sub(r'-\d+$','',Path(k).stem)for i,k in zip(c,qs)]
_,s,n=np.unique(src,return_inverse=True,return_counts=True);assert len(n)==2500
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
def stat(x,w):
    v=np.bincount(c,weights=w*x);z=np.bincount(c,weights=w);assert (z>0).all()
    return [float(v.sum()/z.sum()),*np.quantile((B@v)/(B@z),[.025,.975]).tolist(),int((v>0).sum())]
def null(x,y,g,w):
    within=lambda z:(np.bincount(g,weights=z*w)/np.bincount(g,weights=w))[g]
    return within(x)*within(y)
def test(m,w):
    ar=m[:,1]-m[:,2];qq=m[:,3]-m[:,4];x=ar>0;y=qq<0;hit=x&y
    base={'ar':x,'qq':y,'hit':hit,'opposite':(ar<0)&(qq>0),'deltaAR':ar,'deltaQQ':qq,'diff':ar-qq}
    for k,g in [('class',c),('source',s)]:
        ex=null(x,y,g,w);base['null_'+k]=ex;base['excess_'+k]=hit-ex
    return dict(count=int(hit.sum()),both_classes=int(((np.bincount(c,weights=ar*w)>0)&(np.bincount(c,weights=qq*w)<0)).sum()),**{k:stat(100*v,w)for k,v in base.items()})
ap=np.concatenate(a);assert abs(100*ap[:,0].mean()-30.16071)<1e-5
one=np.ones(len(qs));qsize=np.concatenate(size);pcount=np.concatenate(cnt)
print(qsize[:4],pcount[0]);assert (qsize>0).all()
out={'data':hashlib.sha256(''.join(seg).encode()).hexdigest()}
for k,m in [('all',ap),('gt1000',np.concatenate(tail))]:
    out[k]=test(m,one);out[k+'_by_source']=test(m,1/n[s]);print(k,{j:np.round(u,4) for j,u in out[k].items()if j in ('ar','qq','null_class','null_source','excess_class','excess_source','opposite')})
assert (pcount.sum(2)<=qsize[:,None]).all()
R=(17100-np.sqrt(17100**2-4*qsize))/2
assert np.allclose(R,np.rint(R)) and len(np.unique(R))>1
out['pairs']={}
for i,k in enumerate(['AR','QQ']):
    df,db=((pcount[:,2*i]-pcount[:,2*i+1])/qsize[:,None]).T
    out['pairs'][k]={t:stat(100*x,one)for t,x in [('fix',df),('break',db),('net',df-db)]}
print(out['pairs'],out['all_by_source']['excess_source'])
(r/'decision.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
