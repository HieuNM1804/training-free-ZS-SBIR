from audit import *
from access import words,get,remote
import ast
w=words();parts=list(ast.literal_eval(next(l.split('=',1)[1] for l in (A/'paths.py').read_text().splitlines() if 'part_ids=' in l)))
key='cap286a'
print(remote("print([hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('/kaggle/working/cap286a').glob('*.npy')])"))
f=A/'parts.npy';get('/kaggle/working/cap286a/frozen0.npy',f);ab=np.load(f);assert ab.shape==(len(w),2)
print('most common',sorted(zip(np.bincount(ab[:,0],minlength=len(parts)),parts),reverse=True)[:6]);print([(x,*[parts[j] for j in ab[w.index(x)]]) for x in ('airplane','bell','butterfly','camel','cup','giraffe','piano','table','bicycle','dog','boat','tree','cat','window','apple','truck') if x in w]); rows=[['pilot','split','group','n','fraction','dd','caption','change','lo','hi','net','sketch_only','photo_only','interaction']];examples=[]
for h,run in [(285,'cap285b'),(286,key)]:
 for k in range(2):
  p=A.parent/f'P{h}'/run/str(k);m,y,x=read(p); z=np.concatenate([np.load(p/f)['tokens'] for f,d in json.loads((p/'checksums.json').read_text())]).reshape(len(y),60)
  for r in [True,False]:
   sel=(z[:,1]==z[:,11])==r;u=x[sel,:,0];d=u[:,2]-u[:,1];row=[h,k+1,'same' if r else 'changed',len(d),sel.mean(),u[:,1].mean(),u[:,2].mean(),*ci(d,y[sel])[:3],d.sum()/len(y),*(u[:,3:5]-u[:,1:2]).mean(0),(u[:,2]+u[:,1]-u[:,3]-u[:,4]).mean()];print(*row[:3],np.round(row[3:],3));rows.append(row)
  if h==286:
   for i in range(len(y)):
    a,b=ab[z[i,1]];examples.append([k+1,m['indices'][i],m['names'][y[i]],w[z[i,1]],parts[a],parts[b],w[z[i,11]],*x[i,1:3,0]])
table(A/'top1.csv',rows);table(A/'examples.csv',[['split','id','class','before','part_a','part_b','after','dd','caption'],*examples])
