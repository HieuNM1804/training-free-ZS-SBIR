from audit import *
exec((A/'word_cases.py').read_text(encoding='utf-8-sig').split('rows=')[0]);ix={w:i for i,w in enumerate(text)}
def plural(w):
 if w.endswith('y') and len(w)>1 and w[-2]not in 'aeiou':return w[:-1]+'ies'
 return w+('es' if w.endswith(('s','x','z','ch','sh'))else 's')
pairs=[(i,ix[plural(w)]) for i,w in enumerate(text) if plural(w) in ix];group=np.zeros(len(text),bool);group[np.array(pairs).reshape(-1)]=True
rows=[['split','stat','base','result','delta','lo','hi','classes','nclass','gain','loss']];print(len(pairs),sum(group))
for k in (0,1):
 p=A/f'support279a/{k}';m,y,x=read(p);tk=np.concatenate([np.load(p/f)['tokens']for f,h in json.loads((p/'checksums.json').read_text())]);b=x[:,1,0];u=x[:,5:,0];q=group[tk];v=q.argmax(1);w=u.argmax(1);j=np.arange(len(q));g=u.max(1)>b+20
 print(k,'coverage',q.any(1).mean(),'good',q[j,w][g].mean(),'first',q[:,0][g].mean(),'promoted',np.sum(~q[:,0]&q.any(1)))
 for name,s,h in [('first',u[j,v],u[:,0]),('firstvsRoute',u[j,v],b),('best_restricted',np.where(q,u,0).max(1),b),('oracle_backoff',np.maximum(np.where(q,u,0).max(1),b),b),('best_others',np.where(~q,u,0).max(1),b)]:
  t=[k+1,name,h.mean(),s.mean(),*ci(s-h,y)];rows.append(t);print(name,np.round(t[2:7],3))
 print('first by class',[(m['names'][c],round(u[j,v][y==c].mean())-round(u[y==c,0].mean()))for c in np.unique(y) if abs(u[j,v][y==c].mean()-u[y==c,0].mean())>8])
table(A/'number.csv',rows)
