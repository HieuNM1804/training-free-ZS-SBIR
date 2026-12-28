from audit import *
rows=[['split','sample','group','n','classes','DD','loss','oracle_AP','entries','name_gain_bound','no_hit_gain','oracle_contrib','lo','hi']];groups=[['split','class','n','deep4','contrib','no_name']]
for k,n in enumerate([14179,12694]):
 z=np.load(A.parent/f'P376/{k}.npz');r=z['ranks'];y=z['y'];s=z['scores'][:,k].astype(float)*100;assert len(y)==n
 p=A.parent/f'P350/residual350a/{k}';m,yy,x=read(p);i=m['indices'];assert np.array_equal(yy,y[i]);tokens=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]);w=z['w'][i];hit=(tokens==w[:,None,None]).any(-1);assert np.array_equal(hit[:,0],(r[i,0]<=32)&(r[i,0]>0))
 deep=(r>512).all(1);b=r[:,0]>512;dd=s[:,0];d=x[:,1:,0];print(k+1,'max DD drift',abs(dd[i]-d[:,0]).max());h=hit.any(1);gain=d.max(1)-d[:,0]
 for c in np.unique(y):
  q=y==c;groups.append([k+1,m['names'][int(c)],q.sum(),sum(q&deep),((100-dd)*q*deep).mean(),(r[q,0]==0).sum()])
 for name,q in [('deep4',deep),('other_deep',b&~deep),('outside32',(r>32).all(1))]:
  val=ci(q*(s.max(1)-dd),y);z0=[k+1,'full',name,q.sum(),len(np.unique(y[q])),dd[q].mean(),((100-dd)*q).mean(),s[q].max(1).mean(),((r[q].min(1)<=32)&(r[q].min(1)>0)).sum(),'','',*val[:3]];rows.append(z0);print(z0[:3],np.round(z0[3:9],3))
  q=q[i];base=d[:,0];v=ci(q*gain,yy);row=[k+1,'pilot',name,q.sum(),len(np.unique(yy[q])),base[q].mean(),((100-base)*q).mean(),d[q].max(1).mean(),sum(h&q),((100-base)*q*h).mean(),(gain*q*~h).mean(),*v[:3]];rows.append(row);print(row[:3],np.round(row[3:],4))
table(A/'groups.csv',groups);table(A/'terms.csv',rows)
