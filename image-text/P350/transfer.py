from audit import *
rows=[['split','part','sketch','sources','classes','exact_winner','same','other','diff','lo','hi','correct_same','correct_other','new_same','new_other']]
for k in (0,1):
 p=A/sys.argv[1]/str(k);m,y,x=read(p);sel=m['indices'];ap=x[:,1:,0];dd=ap[:,0];d=ap-dd[:,None];best=d.argmax(1)
 s=np.load(A.parent/'P291'/f'source{k}.npz');assert np.array_equal(s['y'][sel],y);src=s['src'][sel];assert src.min()>=0
 t=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())])
 r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][sel];w=np.load(A.parent/f'P295/eval{k}.npz')['w'][y];hit=(t==w[:,None,None]).any(2);h=hit&~hit[:,:1]
 for name,mask in [('all',np.ones(len(y),bool)),('miss',r>32),('deep',r>512)]:
  vals=[];inds=[]
  for i in np.flatnonzero(mask):
   z=np.flatnonzero((src==src[i])&(np.arange(len(y))!=i));w=np.flatnonzero((src!=src[i])&(y==y[i]));assert np.all(y[z]==y[i]);
   if not len(z) or not len(w):continue
   a=best[z];b=best[w];vals.append([(a==best[i]).mean(),d[i,a].mean(),d[i,b].mean(),hit[i,a].mean(),hit[i,b].mean(),h[i,a].mean(),h[i,b].mean()]);inds.append(i)
  if len(vals):
   u,l,b,q,v,o,j=np.array(vals).T;row=[k+1,name,len(inds),len(set(src[inds])),len(set(y[inds])),u.mean(),l.mean(),b.mean(),*ci(l-b,y[inds])[:3],q.mean(),v.mean(),o.mean(),j.mean()];rows.append(row);print(*[round(z,4) if isinstance(z,float) else z for z in row])
 print('unique',len(set(src)),'repeated',sum(np.bincount(src)>1),'AP<=DD',sum(best==0))
table(A/'transfer.csv',rows)
