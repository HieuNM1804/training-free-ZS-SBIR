from audit import *
W=list(json.loads(Path('freeze.json').read_text())['prompts']);rs=[['split','term','arm','AP','hits200','inversion_percent','positive_dot','fixed_negative_dot','q_prob','positive_prob','fixed_negative_prob']]
for k in range(2):
 z=np.load(f'p722{k}.npz');print(k,'replay max AP',z['maxerr']);C=[x.replace('_',' ')for x in z['classes']];assert z['freeze']==sha(Path('freeze.json'));M=z['ranks'];P=z['probs'];a=z['names'].tolist();assert np.isfinite(M).all() and np.isfinite(P).all();
 for j,w in enumerate(W):
  if w not in C:continue
  i=C.index(w)
  for mode in ('short','old','own'):
   h=a.index('short' if mode=='short' else mode+str(j));v=M[i,h].copy();v[[0,2]]*=100;row=[k+1,w,mode,*v,*P[i,h,j]];rs.append(row)
   if w in ('harp','butterfly','sword','wheelchair','dolphin','parrot'):print(k+1,w,mode,np.round(row[3:],4))
table(A/'reactions.csv',rs)
