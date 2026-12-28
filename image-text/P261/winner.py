from audit import *
from access import words
w=np.asarray(words());rows=[['split','cohort','n','baseline','first','drop1','drop2','drop10','oracle32','loss','recov','lo','hi','fix','break','new','gone']]
for k in range(2):
 p=A/'word261a'/str(k);m,y,x=read(p);a=np.concatenate([np.load(p/f)['tokens'] for f,_ in json.loads((p/'checksums.json').read_text())]);u=x[:,:,0];base=u[:,1];first=u[:,5];delete=u[:,2];truth=np.array(m['names'])[y];match=w[a]==truth[:,None];valid=np.isin(truth,w);rank=np.where(match.any(1),match.argmax(1)+1,33);use=u[:,5:].max(1)
 for label,g in [('exact1',rank==1),('next',(rank>1)&(rank<33)),('miss',(rank==33)&valid),('absent',~valid),('mid',(base>=20)&(base<80)),('weak1',first<20),('strong1',first>=80),('all',base>=0)]:
  d=(delete-base)*g;z=[k+1,label,g.sum(),*[v[g].mean() for v in [base,first,delete,u[:,3],u[:,4],use]],np.mean((100-base)*g),*ci(d,y)[:3],*x[g,2,4:8].mean(0)/100];rows.append(z);print(k+1,label,np.round(z[2:13],2))
 print('bound drop only',np.maximum(base,delete).mean(),'any single drop',np.max(u[:,1:5],1).mean())
table(A/'winner.csv',rows)
