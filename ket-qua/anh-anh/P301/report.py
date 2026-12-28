from audit import *
from access import get,remote,words
from collections import Counter
vocab=words();rows=[['split','group','n','DD','top1','oracle5','oracle32','oracle512','all_vocab','name','oracle32_or_DD','mass32','mass512','new_winners','nonliteral']];cl=[['split','class','n','dd','best32','top1','winners']]
for k in range(2):
 f=A/f'{k}.npz';root=f'/kaggle/working/rank288a/{k}/';
 if not f.exists():
  import time
  for _ in range(40):
   log=remote(f"print(Path('{root}one301.log').read_text()[-600:])")
   if 'done' in log or 'Error' in log:break
   time.sleep(6)
  print(log);assert 'done' in log;get(root+'one301.npz',f)
 m,y,x=read(A.parent/'P288/rank288a'/str(k));z=np.load(f);r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];assert np.array_equal(z['y'],y);ap=z['v'].astype('f8')*100;dd=x[:,0];w=z['w'][y];b=z['b'][:,2];g=z['gt']*100;h=z['h'];diff=((w[:,None]==h).any(1)!=((r>0)&(r<=32)));print('boundary mismatch',sum(diff));assert not sum(diff) and np.array_equal(w<0,r<=0) and len(y)==[14179,12694][k];print('min',np.diff(ap,axis=1).min())
 for tag,u in [('all',np.ones_like(r,bool)),('covered',w>=0),('top32',(r>0)&(r<=32)),('miss32',r>32),('tail',r>512),('missing',w<0)]:
  a=ap[:,2];win=(a>dd+20)&u;row=[k+1,tag,u.sum(),dd[u].mean(),*ap[u].mean(0),z['whole'][u].mean()*100,g[u&(w>=0)].mean() if np.any(u&(w>=0))else '',np.maximum(dd,a)[u].mean(),np.maximum(a-dd,0)[u].sum()/len(y),np.maximum(ap[:,3]-dd,0)[u].sum()/len(y),sum(win),sum(win&(b!=w))];print(','.join(str(round(t,3)) if not isinstance(t,str) else t for t in row));rows.append(row)
 for i,c in enumerate(m['names']):
  u=(y==i)&(r>512)
  if not sum(u):continue
  def common(t):return ' '.join(f'{vocab[idx]}({j})' for idx,j in Counter(t[u]).most_common(5))
  cl.append([k+1,c,u.sum(),dd[u].mean(),ap[u,2].mean(),common(h[:,0]),common(b)])
 for a in sorted([v for v in cl[1:]if v[0]==k+1],key=lambda v:-v[2])[:6]:print(a[1:])
table(A/'sufficiency.csv',rows);table(A/'words.csv',cl)

