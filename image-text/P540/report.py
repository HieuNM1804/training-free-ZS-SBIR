from audit import *
rows=[['split','menu','select','n','word','route','diff','lo','hi','pos','classes','gain','loss','ties_pct']];ck=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P539/terms{k}.npz');p=np.load(A.parent/f'P302/{k}.npz');z=np.load(A.parent/f'P301/{k}.npz');y=a['y'];idx=a['idx'];h=a['proposals'];q=z['h'][idx];v=a['v'];assert all(np.array_equal(a[f],b[f])for f in ('idx','y','psha','qsha','choice'));assert np.array_equal(y,p['y'][idx])and np.array_equal(p['group'],a['side']);err=abs(v[:,2,0]-b['scores'][:,k]);check=[int((h!=q).sum()),int((np.sort(h)!=np.sort(q)).sum()),float(err.max())];print(k,check);ck.append(check);assert err.max()<.0001
 T=p['ap'][:,h,y[:,None]].astype(float);R=v[:,:2,0,1:].transpose(1,0,2).astype(float);n=len(y);i=np.arange(n);mask=h==a['w'][:,None]
 for tag,m in [('excluded',mask),('any',np.zeros_like(mask))]:
  for who,V in [('word',T),('route',R),('P538',None),('first',None)]:
   if V is None:
    if tag=='excluded':continue
    win=np.tile(a['choice'][:,0] if who=='P538'else np.zeros(n,int),(2,1));ties=0
   else:
    val=np.where(m[None],-1,V);win=val.argmax(2);ties=100*((val==val.max(2,keepdims=True)).sum(2)>1).mean();assert not m[i,win].any()
   x,u=[100*np.stack([v0[1-t,i,win[t]]for t in [0,1]]).mean(0)for v0 in [T,R]];r=[k+1,tag,who,n,x.mean(),u.mean(),*ci(u-x,y),ties];rows.append(r);print(k+1,tag,who,np.round(r[4:9],4),round(ties,3))
table(A/'cross.csv',rows);(A/'checks.json').write_text(json.dumps(ck))
