from audit import *
rows=[['split','data','family','policy','n','map','gain','lo','hi','out512','out512found','out512impact']];uniq=[['split','over','new_top32','new_deep','unique_map','lo','hi','win_queries']]
for k in (0,1):
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);a=np.load(A.parent/f'P376/{k}.npz');b=np.load(A.parent/f'P468/{k}.npz');j=np.array(m['indices']);z=a['scores'][:,k,:].astype(float)*100;r=a['ranks'];h=(r>0)&(r<=32);tail=r[:,0]>512
 assert np.array_equal(a['y'][j],y) and np.array_equal(y,b['y']) and np.all(np.bincount(y)==40)
 assert str(a['psha'])==m['psha'] and str(a['gallery'])==m['gallery']
 def show(ap,hit,lab,deep,scope,tag):
  d=ap-ap[:,:1];new=hit&~hit[:,:1]
  for rule,q in [('ap',d),('new32',d*new),('unchanged32',d*(hit==hit[:,:1]))]:
   g=q.max(1);row=[k+1,scope,tag,rule,len(d),ap[:,0].mean()+g.mean(),*ci(g,lab)[:3],deep.sum(),(new.any(1)&deep).sum(),(g*deep).mean()];rows.append(row);print(*row[:5],np.round(row[5:],4))
 show(z,h,a['y'],tail,'full','A')
 t=np.concatenate([np.load(p/f)['tokens']for f,_ in json.loads((p/'checksums.json').read_text())]);hh=(t==a['w'][j,None,None]).any(2);dd=x[:,1,0]
 assert np.array_equal(hh[:,0],b['hit'][:,0]) and np.array_equal(hh[:,0],h[j,0]) and np.allclose(dd,b['scores'][:,k,0].astype(float)*100)
 print('drift',abs(dd-z[j,0]).max(),abs(dd-z[j,0]).mean()); assert abs(dd-z[j,0]).mean()<.01
 cases={'A':(z[j,1:],h[j,1:]),'B':(100*b['scores'][:,k,1:2].astype(float),b['hit'][:,1:2]),'C':(x[:,2:,0],hh[:,1:])}
 for tag in ['A','B','C','AB','AC','BC','ABC']:
  ap=np.column_stack([dd]+[cases[u][0] for u in tag]);hit=np.column_stack([hh[:,0]]+[cases[u][1]for u in tag]);show(ap,hit,y,tail[j],'pilot',tag)
  if 'B' not in tag:
   unique=~hit.any(1)&b['hit'][:,1];benefit=np.maximum(cases['B'][0][:,0]-ap.max(1),0);row=[k+1,tag,unique.sum(),(unique&tail[j]).sum(),*ci(benefit,y)[:3],(benefit>0).sum()];print('extra',row);uniq.append(row)
table(A/'oracle.csv',rows);table(A/'extra.csv',uniq)
