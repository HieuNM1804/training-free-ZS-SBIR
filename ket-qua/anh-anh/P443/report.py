from audit import *
from collections import defaultdict
p=A.parent
for f,h in json.loads((p/'P442/locked.json').read_text()).items():assert sha(p/'P442'/f)==h
rows=[['split','stratum','metric','anchors','same','different','excess','lo','hi','pos_classes','classes','gain','loss']];checks=[]
for k in (0,1):
 z=np.load(p/f'P442/{k}.npz');b=np.load(p/f'P376/{k}.npz');s=np.load(p/f'P291/source{k}.npz');m=json.loads((p/f'P288/rank288a/{k}/done.json').read_text());u=s['src'];y=z['y'];g=z['g'];idx=z['ids'];ptr=z['ptr'];n=np.diff(ptr);active=n>0
 assert np.array_equal(s['y'],y) and np.array_equal(y,b['y']) and np.array_equal(z['ap'],b['scores'][:,k])
 assert (u>=0).all() and np.array_equal(y,g[u]) and all(str(z[f])==m[f] for f in ('qsha','psha','gallery')) and all(str(z[f])==str(b[f]) for f in ('gridsha','psha','gallery'))
 assert ptr[0]==0 and ptr[-1]==len(idx) and (n>=0).all() and n.max()<=200 and (n<=np.load(p/f'P439/{k}.npz')['diag'][:,4]).all()
 sets=[set(idx[a:h]) for a,h in zip(ptr[:-1],ptr[1:])];assert all(len(t)==l for t,l in zip(sets,n))
 assert np.all(g[idx]!=np.repeat(y,n));C=int(y.max()+1);hist=np.zeros((len(y),C));np.add.at(hist,(np.repeat(np.arange(len(y)),n),g[idx]),1)
 hist/=np.maximum(n,1)[:,None];binid=np.floor(np.log2(np.maximum(1,n))).astype(int);summ=defaultdict(list)
 h=np.load(p/f'P301/{k}.npz');top=h['h'][:,0];assert np.array_equal(h['y'],y)
 def store(tag,i,js,vals):
  sibling=u[js]==u[i];ok=sibling&(js!=i);diff=~sibling
  if not ok.any() or not diff.any():return
  summ[tag].append((i,vals[ok].mean(0),vals[diff].mean(0)))
 for c in np.unique(y):
  J=np.flatnonzero(y==c);js=J[active[J]]
  for i in J:
   store('unconditional',i,J,(active[J]&active[i])[:,None].astype(float))
   if not active[i]:continue
   dot=hist[js]@hist[i];idmatch=np.array([len(sets[i]&sets[j]) for j in js])/(n[js]*n[i]);vals=np.stack((dot,idmatch),axis=1)
   store('both',i,js,vals)
   # Fixed anchor and same partner severity for the two sides, weighted by eligible siblings.
   others=js[(u[js]==u[i])&(js!=i)];pairs=[]
   for t in others:
    ref=(u[js]!=u[i])&(binid[js]==binid[t]);this=(js==t)
    if ref.any():pairs.append(np.stack([vals[this][0],vals[ref].mean(0)]))
   if pairs:summ['matched'].append((i,*np.mean(pairs,axis=0)))
   comp=defaultdict(list)
   for t in others:
    own=vals[js==t][0];diff=u[js]!=u[i];sev=diff&(binid[js]==binid[t]);word=diff&(top[js]==top[t]);both=word&sev
    if word.any():comp['word'].append([own,vals[word].mean(0)])
    if both.any():
     l=vals[both].mean(0);r=vals[sev].mean(0)
     for label,x in [('both_controls',[own,l]),('matched_overlap',[own,r]),('word_effect',[l,r])]:comp[label].append(x)
   for label,x in comp.items():summ[label].append((i,*np.mean(x,axis=0)))
 for tag,rec in summ.items():
  ii,a,b=zip(*rec);ii=np.array(ii);a=100*np.array(a);b=100*np.array(b);assert len(ii)==len(set(ii))
  for j,metric in enumerate(['both_active'] if tag=='unconditional' else ['same_class','same_id']):
   row=[k+1,tag,metric,len(ii),a[:,j].mean(),b[:,j].mean(),*ci(a[:,j]-b[:,j],y[ii])];rows.append(row);print(*row[:4],np.round(row[4:9],5),row[9:11])
 assert len(summ['matched'])<=len(summ['both'])<=int(active.sum());scores=100*z['ap'][:,0].astype('f8')
 checks.append(dict(ext=k+1,n=len(y),nphoto=len(g),active=int(active.sum()),matched=len(summ['matched']),entries=len(idx),DD=float(scores.mean()),active_ap=float(scores[active].mean()),active_loss=float(((100-scores)*active).mean()),nonactive_ap=float(scores[~active].mean()),AP_P376_exact=True))
 print(checks[-1])
table(A/'overlap.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
