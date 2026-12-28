from audit import *
rows=[['ext','target','n','gap','abs_gap','within5','within1','cross_vs_first','strictly_worse','loss','gain','median_gap']]
for k in [0,1]:
 a,b=[np.load(A.parent/f'P301/{j}.npz') for j in [k,1-k]];p,q=[np.load(A.parent/f'P302/{j}.npz') for j in [k,1-k]];y=a['y'];names=json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text())['names'];w=a['w'][y];src={word:i for i,word in enumerate(b['w']) if word>=0};ok=np.isin(w,list(src));r=y[ok];v=w[ok];h=a['h'][ok];u=np.array([src[x]for x in v]);j=np.arange(len(h));f=(h!=v[:,None]).argmax(1);assert np.array_equal(y,p['y']);out=[]
 for t in [0,1]:
  targets=p['ap'][1-t,h,r[:,None]];winners=[np.where(h!=v[:,None],ap,-1).argmax(1)for ap in [p['ap'][t,h,r[:,None]],q['ap'][t,h,u[:,None]]]];x,z=winners;assert (h[j,x]!=v).all()and(h[j,z]!=v).all();out.append(np.stack([targets[j,f],targets[j,x],targets[j,z],x==z],1))
 assert len(np.unique(r))==4 and len(j)==2231
 m=np.concatenate(out,0).astype(float);ys=np.tile(r,2);e=m[:,3]==0;delta=(m[:,2]-m[:,1])*100;assert (abs(delta[~e])==0).all();print('agree',k,(~e).mean())
 for c in [*np.unique(r),-1]:
  sel=e&(ys==c) if c>=0 else e
  d=delta[sel];row=[k+1,names[c] if c>=0 else 'all',len(d),d.mean(),abs(d).mean(),100*(abs(d)<=5).mean(),100*(abs(d)<=1).mean(),100*(m[sel,2]-m[sel,0]).mean(),100*(d<0).mean(),np.minimum(d,0).mean(),np.maximum(d,0).mean(),np.median(abs(d))];rows.append(row);print(*row[:3],np.round(row[3:],3))
 ref=next(t for t in csv.DictReader((A.parent/'P510/transfer.csv').open())if t['class']=='all'and int(t['target'])==k+1);assert abs(float(ref['regret'])+delta.mean())<1e-6
table(A/'gaps.csv',rows)
