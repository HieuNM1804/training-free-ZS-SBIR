from data236 import read,words,R,np,csv,Path
p=Path(__file__).resolve().parent;rows=[['split','role','top','n','win_support','rival_support','positive_higher','positive_lower','rank_both','wins_on_hit','loss_on_hit']];r=np.load(p/'wordstats.npy').reshape(-1,4,2,3)
for k in range(2):
 _,y,x,h,v,ids,t=read(k);a=np.load(R/str(k)/'dominance.npz')['a'];s=a[:,15]!=a[:,16];ok=a[:,3]==1;hit=lambda j:(ids[:,0,:]==a[:,j,None]).any(1);b=r[:len(x)];r=r[len(x):];assert np.array_equal(~s,(b[...,0]==0).all((1,2)))
 for role,m in [('wrong',s&~ok),('right',s&ok)]:
  for j in [1,2]:
   win,rival=b[:,0,:,j].T;higher=win>rival;lower=win<rival;both=m&hit(15)&hit(16);row=[k+1,role,10**j,m.sum(),win[m].mean(),rival[m].mean(),higher[m].mean(),lower[m].mean(),both.sum(),higher[both].mean(),lower[both].mean()];rows.append(row);print(k+1,role,np.round(row[2:],3))
with (p/'support.csv').open('w',newline='') as f:csv.writer(f).writerows(rows)
