from audit import *
from data236 import read as ref
rows=[['split','kind','n','rate','mean_AP','weighted_loss','q_weight','wp','wn','share','rev','blank']]
for k in range(2):
 _,y,x,h,v,ids,t=ref(k);a=np.load(A.parent/'P236'/str(k)/'dominance.npz')['a'];assert np.array_equal(a[:,1],t[:,6]);ok=a[:,3]==1
 same=a[:,15]==a[:,16];q1=a[:,15]==ids[:,0,0];rev=(a[:,5]-a[:,6]>1.2e-7)&((a[:,5]-a[:,6])-(a[:,20]-a[:,13])<-1.2e-7)
 ap=100*x[:,6,0 if not k else 2];print('AP sanity',k,x[:,6,:6].mean(0));assert ap.max()<=100.01 and ap.mean()>50
 for name,m in [('good',ok),('collision',~ok&same),('distinct',~ok&~same),('other1',~ok&~same&q1),('other2+',~ok&~same&~q1),('no_dom',~ok&~rev)]:
  p=lambda b:float(b[m].mean());row=[k+1,name,int(m.sum()),100*m.mean(),p(ap),((100-ap)*m).mean(),*map(p,[a[:,17],a[:,18],a[:,19],a[:,11],rev,x[:,6,4]==0])];print(k+1,name,np.round(row[2:],3));rows.append(row)
table(A/'collision.csv',rows)

