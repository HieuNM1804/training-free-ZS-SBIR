from audit import *
w=json.loads((A.parent/'P717/names.json').read_text()); rows=[['split','readout','term','estimate','lo','hi','positive','classes']]; terms=[['split','word','readout','fixed','selection','total']]
for k in (0,1):
 z=np.load(f'p728{k}.npz');p=np.load(f'p727{k}.npz');C=[x.replace('_',' ')for x in z['classes']];i=np.array([j for j,x in enumerate(C)if x in w]);u=np.array([w.index(C[j])for j in i]);v=z['v'].astype('f8')[i,:,u,:]*100
 for j,readout in [(0,'cosine'),(2,'posterior')]:
  b=v[:,j,1];f=v[:,j+1,2+j//2];t=v[:,j+1,1];assert (t<=f+1e-5).all() and np.allclose(f-b+t-f,t-b)
  for key,x in [('fixed',f-b),('selection',t-f),('total',t-b)]:
   r=[k+1,readout,key,*ci(x,i)[:5]];print(*r[:3],np.round(r[3:],4));rows.append(r)
  for m,h in enumerate(i):terms.append([k+1,C[h],readout,f[m]-b[m],t[m]-f[m],t[m]-b[m]])
table(A/'selection.csv',rows);table(A/'selection_terms.csv',terms)
