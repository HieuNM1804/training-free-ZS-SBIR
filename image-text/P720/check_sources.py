from audit import *
freeze=json.loads((A/'freeze.json').read_text()); W=list(freeze['prompts']); rows=[['split','term','arm','n','base','old_alone','new_alone','gain','lo','hi','win_n','lose_n','other_gain','q','p']]
for k in (0,1):
 f=np.load(A/f'fresh{k}.npz'); z=np.load(A/f'p721{k}.npz'); y=z['y'];ap=z['ap'].astype('f8')*100; C=[s.replace('_',' ')for s in f['classes']]; names=z['names'].tolist();R=np.random.default_rng(42); assert f['sources']==len(y) and len(set(z['idx']))==len(y) and f['overlap']==0
 for h,w in enumerate(W):
  if w not in C:continue
  mask=y==C.index(w); m=int(mask.sum()); draws=R.integers(m,size=(10000,m)); j=names.index('old'+str(h));
  for mode in ['own','global']:
   ix=names.index(mode+str(h));v=ap[mask];d=v[:,ix]-v[:,0];lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5]);row=[k+1,w,mode,m,*v[:,[0,j,ix]].mean(0),d.mean(),lo,hi,(d>0).sum(),(d<0).sum(),(ap[~mask,ix]-ap[~mask,0]).mean(),*freeze['prompts'][w][mode]];rows.append(row)
   if mode=='own':print(k+1,w,m,np.round(row[4:10],3),row[10:12])
 print('gallery',z['p'][:,0].sum(), 'total queries',len(y),'classes',len(C))
table(A/'isolated.csv',rows)
for arm in ['own','global']:
 a=[r for r in rows[1:] if r[2]==arm];print(arm,'improved,neutral,decline',sum(r[7]>0 for r in a),sum(r[7]==0 for r in a),sum(r[7]<0 for r in a));print('strictly above old and short',sum(r[6]>max(r[4:6])for r in a))
