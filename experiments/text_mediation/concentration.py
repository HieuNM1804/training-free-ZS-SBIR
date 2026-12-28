from data236 import read,words,R,np,csv,Path
p=Path('ket-qua/anh-anh/P249');rows=[['split','wins','w_rank','n','AP','sketch','photo','other_photo','mean_share','dominance','q1','q10','counter_q10','rev']]
for k in range(2):
 n,y,x,h,v,ids,t=read(k);a=np.load(R/str(k)/'dominance.npz')['a'];assert np.array_equal(a[:,1],t[:,6]);s=a[:,15]!=a[:,16];ok=a[:,3]==1;first=ids[:,0,0]==a[:,15];hit=lambda j:(ids[:,0,:]==a[:,j,None]).any(1);rev=(a[:,5]-a[:,6]>1.2e-7)&((a[:,5]-a[:,6])-(a[:,20]-a[:,13])<-1.2e-7)
 for i in range(2):
  for tag,u in [('all',s),('tail',s&~first),('far',s&~hit(15)),('same',~s)]:
   m=u&(ok==i);row=[k+1,i,tag,int(m.sum()),*(b[m].mean() for b in [x[:,6,2 if k else 0]*100,a[:,17],a[:,18],a[:,19],a[:,11],a[:,11]>.5,first,hit(15),hit(16),rev])];rows.append(row)
   if tag=='tail':print('tail',k+1,i,np.round(row[3:],4))
with (p/'concentration.csv').open('w',newline='') as f:csv.writer(f).writerows(rows)
