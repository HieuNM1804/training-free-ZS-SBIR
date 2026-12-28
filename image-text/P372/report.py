from audit import *
rows=[['ext','arm','n_pairs','fp64_disagree','ratio','choices_changed','mAP','delta','lo','hi','wins','classes','positive','negative','ap_recovery','net_name_recovery']]
for k in (0,1):
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);ap=x[:,1:,0];i=np.arange(len(y));tokens=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]);w=np.load(A.parent/f'P295/eval{k}.npz')['w'][y];h=(tokens==w[:,None,None]).any(2)
 z=np.load(A/f'{k}.npz');v=z['v'];assert np.isfinite(v).all();J=v[:,0];idx=J.argmax(1);old=np.load(A.parent/f'P371/{k}.npz')['selector'][:,0].argmax(1);print('max fp64 drift',abs(np.load(A.parent/f'P371/{k}.npz')['selector'][:,0]-J).max())
 gain=(J[i,idx]-J[:,0]).mean();gap=(ap[:,0]-ap[i,idx]).mean()
 for arm,C in [('full',np.zeros_like(J)),('remove',v[:,1]),('shuffle',v[:,2])]:
  a=(J-C).argmax(1);ratio=(C[i,idx]-C[:,0]).mean()/gain;dd=ap[i,a]-ap[:,0];rr=[k+1,arm,len(z['a']),(old!=idx).sum(),ratio,(a!=idx).sum(),ap[i,a].mean(),*ci(dd,y),1+dd.mean()/gap,int(h[i,a].sum())-int(h[i,idx].sum())];print(arm,np.round(rr[2:],5));rows.append(rr)
table(A/'results.csv',rows)

