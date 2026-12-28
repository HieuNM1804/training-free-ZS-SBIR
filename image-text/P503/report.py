from audit import *
rows=[['ext','group','depth','n','single','midpoints','new','blocked','pct_new','lo','hi']]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');ref=np.load(A.parent/f'P502/terms{k}.npz');assert all(np.array_equal(a[key],ref[key]) for key in ('y','idx','qsha','psha','wi'));r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];v=a['ranks'];y=a['y'];m=a['wi']>=0;idx=np.arange(23);ii,jj=np.triu_indices(23,1);common=a['common'][:,ii,jj];mid=a['obs'];assert np.array_equal(r[m]>32,v[m,0]>32) and np.array_equal(r[m]>512,v[m,0]>512)
 for t in (32,512):
  g=m&(r>t);single=v[g].min(1)<=32;assert (mid[g]>=common[g]).all()
  for tag,mask in [('any',jj>0),('early',jj<=10),('late',ii>10),('cross',(ii<=10)&(jj>10)),('attn',(ii%2==1)&(jj%2==1)),('MLP',(ii%2==0)&(ii>0)&(jj%2==0)),('mixed',(ii%2!=jj%2)&(ii>0))]:
   match=mid[g][:,mask].min(1)<=32;new=match&~single;blocked=common[g][:,mask].min(1)>32;row=[k+1,t,tag,int(g.sum()),int(single.sum()),int(match.sum()),int(new.sum()),int(blocked.sum()),*ci(new*100.,y[g])[:3]];rows.append(row)
   if t==512 or tag=='any':print(*row[:8],np.round(row[8:],2))
table(A/'midpoints.csv',rows)
