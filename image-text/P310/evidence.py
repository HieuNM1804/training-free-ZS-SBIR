from audit import *
rows=[['split','group','role','n','collision','delta','lo','hi','mass32','APsingle_norm','deltaAPsingle','actualAP']]
for k in (0,1):
 d=A/'null310a'/str(k);m,y,x=read(d);j=np.array(m['indices']);files=sorted(d.glob('part*.npz'));z=np.vstack([np.load(f)['tokens'] for f in files]).reshape(len(y),6,32);ww=np.vstack([np.load(f)['ww'] for f in files]);ap=np.load(A.parent/'P302'/f'{k}.npz')['ap'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'][j];v=ap.argmax(-1)[:,z[:,:3]];w=(v[...,None]==np.arange(ap.shape[2])).sum(-2);w[:,np.arange(len(y)),:,y]=0;obs=(w*(w-1)).sum(-1).mean(0)/992*100;u=ap[:,z[:,0],y[:,None]].mean(0)*100;mass=ww.sum(-1);expected=(ww*u[:,None]).sum(-1)/mass
 for tag,g in [('all',r!=0),('tail',r>512)]:
  for i,role in enumerate(['DD','excess','raw']):
   a=[k+1,tag,role,g.sum(),obs[g,i].mean(),*ci((obs[:,i]-obs[:,0])[g],y[g])[:3],mass[g,i].mean(),expected[g,i].mean(),(expected[g,i]-expected[g,0]).mean(),x[g,i+1,0].mean()];rows.append(a);print(k+1,tag,role,np.round(a[3:],4))
table(A/'evidence.csv',rows)
