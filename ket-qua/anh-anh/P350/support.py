from audit import *
rows=[['split','policy','n','mAP','delta','L','H','wins','C','up','down','entered','left','deep','median_choice','same_name_gain']]
for k in range(2):
 p=A/sys.argv[1]/str(k);m,y,x=read(p);sel=m['indices'];ap=x[:,1:,0];d=ap-ap[:,:1];i=np.arange(len(y));tokens=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]);r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][sel];w=np.load(A.parent/f'P295/eval{k}.npz')['w'][y];h=(tokens==w[:,None,None]).any(2)
 def measure(role,a):
  g=d[i,a];enter=h[i,a]&~h[:,0];lost=h[:,0]&~h[i,a];z=[k+1,role,len(y),ap[i,a].mean(),*ci(g,y),enter.sum(),lost.sum(),sum(enter&(r>512)),np.median(a),g[~(enter|lost)].sum()/len(y)];rows.append(z);print(role,np.round(z[3:7],3),*z[11:15])
 counts=h[:,1:].sum(1);print('DD miss -> frequency under knockouts',np.bincount(counts[r>32]),np.bincount(counts[r>512]));print('per-layer deep signed delta',np.round(d[r>512].mean(0),2));
 support=np.stack([np.bincount(z.ravel(),minlength=32875)[z].sum(-1) for z in tokens]);measure('max_stability',support.argmax(1));measure('min_stability',support.argmin(1));
 for l in [1,9,17,19,21,22]:measure('oracle_DD_or_'+str(l),l*(d[:,l]>0))
 for lo,hi in [(1,7),(7,15),(15,23)]:
  a=d[:,lo:hi].argmax(1)+lo;measure(f'oracle_{lo}_{hi}',np.where(d[i,a]>0,a,0))
 # Do the most useful interventions transfer to random halves of dev queries?
 sim=np.sort(d[:,1:].reshape(len(np.unique(y)),40,-1).mean(1).mean(0));print('max fixed',sim[-1])
table(A/'support.csv',rows)
