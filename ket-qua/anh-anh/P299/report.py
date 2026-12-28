from audit import *
rows=[['split','variant','base','tail','tail_win','tail_flip','tail_gain','easy_lost','held_gain','overall_rank1','overall_change','lo','hi']]
for k in range(2):
 m,y,x=read(A.parent/'P288/rank288a'/str(k));z=np.load(A/f'{k}.npz');v=z['s'];ids=z['ids'];a=v.argmax(2);name=ids[a];hit=name==y[:,None];h=hit[:,0];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];closed=np.load(A.parent/'P298'/f'{k}.npz');ok=r>0;tail=r>512;truth=np.argmax(ids[None,:]==y[:,None],1);t=np.arange(len(y));assert np.sum((closed['rank']==1)!=h)<5
 g=closed['x'][:,2].astype('f8')*100-x[:,0];names=[row['input'] for row in csv.DictReader(open(A.parent/'P290/results.csv')) if row['split']==str(k+1)];print(k,len(y),names)
 for j,tag in enumerate(names):
  b=hit.any(1) if tag=='any' else hit[:,j];b0=(v[t,:,truth]>v[t,:,a[:,0]]).any(1) if tag=='any' else v[t,j,truth]>v[t,j,a[:,0]]
  diff=b.astype(int)-h;row=[k+1,tag,(tail&h).sum(),sum(tail),sum(tail&b),sum(tail&b0&~h),(g*tail*b).mean(),sum(h&~b),np.mean(g*b),sum(b),*ci(diff[ok]*100,y[ok])[:3]];rows.append(row)
  if j<5 or j==24 or row[4]>row[2]+70:print(tag,np.round(row[4:],3))
table(A/'rivals.csv',rows)
