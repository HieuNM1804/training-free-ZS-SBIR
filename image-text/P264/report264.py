from audit import *
rows=[['split','group','role','n','mAP','delta','lo','hi','won','C','up','down','raw','P','ties','mAP_gt80','empty_at_precision_cut']]
for k in [0,1]:
 p=A/'specific264a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);j=np.array(m['indices']);a,b,u=read(A.parent/'P241/pair241a'/str(k));assert np.array_equal(b[j],y) and np.all(np.bincount(y)==40) and all(a[t]==m[t] for t in ['n','psha','model','gallery']);ck=json.loads((p/'checks264.json').read_text())['route264'];assert all(t['tol']for t in ck.values());assert np.abs((x[:,:2,0]-u[j][:,[0,4],0]).mean(0)).max()<.01
 base=x[:,1,0];r=np.arange(len(y))
 for tag,g in [('all',y>=0),('low',base<20),('mid',(base>=20)&(base<80)),('high',base>=80)]:
  opt=[('best'+str(n),5+x[:,5:5+n,0].argmax(1))for n in [2,5,10,32]]
  for role,idx in [*[(name,i) for i,name in enumerate(['CLIP','Route','no1','no2','no10']+['word%d'%i for i in range(1,33)])],*opt]:
   z=x[r,idx][g];v=z[:,0];row=[k+1,tag,role,len(v),v.mean(),*ci(v-base[g],y[g]),*z[:,[3,1,2]].mean(0),(v>80).sum(),(z[:,1]==0).sum()];rows.append(row)
   if role in ['word1','Route','best10','best32','no1']and tag in ['all','low']:print(k+1,tag,role,np.round(row[4:8]+row[-5:-3],3))
if len(rows)>1:table(A/'scores.csv',rows)

