from audit import *
rows=[['split','sample','term','change','lo','hi','wins','nc','grosspos','grossneg']];s=[]
for k in (0,1):
 z=np.load(f'p729{k}.npz');p=np.load(f'p727{k}.npz');assert all(np.array_equal(z[x],p[x]) for x in ['idx','extra','classes','y','bank','model']);assert z['checks'].max()<.00005; y=z['y'];n=len(z['idx']);v=z['v'].astype('f8');e=abs(v[:,:4]-p['ap'][:,[0,4,6,1]]);print('replay',k,e.mean(),e.max());assert e.mean()<1e-4
 assert abs(v[:,4:9].sum(1)-v[:,0]+v[:,3]).max()<1e-6
 for g,ix in [('pilot',slice(n)),('repeat',slice(n,None))]:
  b,q,p1,both,neither,new,gone,shared,empty,num,h0,hq,hp,hb=v[ix].T;C=y[ix];print(k+1,g,len(C))
  for key,d in [('ap_loss',b-both),('q_effect',.5*(b-q+p1-both)),('p_effect',.5*(b-p1+q-both)),('interaction',q+p1-b-both),('new',new),('gone',gone),('net',new+gone),('shared',shared),('neither',neither),('zero',empty),('count',num/100),('lost_hits',(h0-hb)/100)]:
   r=[k+1,g,key,*ci(100*d,C)];rows.append(r);print(key,np.round(r[3:6],3))
  for i in np.unique(C):
   m=C==i;s.append([k+1,g,int(i),m.sum(),*[(a[m]*100).mean()for a in [b-both,new+gone,shared,neither,empty]]])
table(A/'loss729.csv',rows);table(A/'classes729.csv',[['split','sample','class','n','loss','turnover','shared','neither','zero'],*s]);
