from audit import *
rows=[['split','class','rival','outside512','wrong','fraction','wrong_half2','n_half2','auc_half2','balanced_half2','cost_half2']];summary=[['split','hard_auc','hard_binary','random_auc','repeat_pct','all_loss_top_rival','n_holdout','oracle_total_val']]
for k in range(2):
 m,y,x=read(A.parent/'P288/rank288a'/str(k));z=np.load(A/f'{k}.npz');s=z['s'][:,0,:];ids=z['ids'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];g=np.load(A.parent/'P298'/f'{k}.npz')['x'][:,2].astype('f8')*100-x[:,0];top=s.argmax(1);tail=r>512
 # Within-class random split by source. Test descriptive reproducibility, no independent validation.
 source=np.load(A.parent/'P291'/f'source{k}.npz');src=source['src'];assert np.array_equal(source['y'],y) and min(src)>=0
 rng=np.random.default_rng(42);train=rng.random(max(src)+1)[src]<.5;assert len(set(src[train]) & set(src[~train]))==0;test=tail&~train;allr=[]
 for i,a in enumerate(ids):
  fit=tail&train&(y==a)&(top!=i);j=np.bincount(top[fit],minlength=len(ids)).argmax();tst=test&(y==a);w=tst&(top==j)
  def measure(j):
   u=s[tst,i]-s[tst,j];b=test&(y==ids[j]);v=s[b,i]-s[b,j];auc=(u[:,None]>v).mean();acc=((u>0).mean()+(v<0).mean())/2;return 100*auc,100*acc
  row=[k+1,m['names'][a],m['names'][ids[j]],sum(tail&(y==a)),sum(fit),(top[fit]==j).mean(),sum(w),sum(tst),*measure(j),g[w].sum()/len(y)];rows.append(row);allr.append([*measure(j),np.mean([measure(b)[0]for b in range(len(ids))if b!=i]),sum(w),g[w].sum()]);
 u=np.array(allr);summary.append([k+1,*u[:,:3].mean(0),100*u[:,3].sum()/sum(test&(ids[top]!=y)),100*u[:,4].sum()/g[test].sum(),sum(test),g[test].sum()/len(y)]);print(summary[-1]);print(sorted([r for r in rows[1:] if r[0]==k+1],key=lambda r:-r[-1])[:3])
table(A/'by_source.csv',rows);table(A/'by_source_summary.csv',summary)
