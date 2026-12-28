from audit import *
rows=[['split','low','high','n','DD_half','best_transfer','shuffled','gain','lo','hi','vs_shuf','slo','shi','never_better_pct','share_pos_gain_never_pct','no_joint_winner_pct','share_no_joint_pct']]
for k in (0,1):
 a=np.load(A.parent/f'P294/{k}.npz');b=np.load(A.parent/f'P316/{k}mass316.npz');z=np.load(A.parent/f'P302/{k}.npz');words=np.load(A.parent/f'P301/{k}.npz');y=z['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert all(np.array_equal(y,j['y']) for j in (a,b,words));h=words['h'];w=words['w'][y];assert not (h[r>32]==w[r>32,None]).any()
 x=z['x'].astype('f8')*100;d,oracle,rand=x.mean(0)[:,[0,3,4]].T;never=(x[:,:,3]<=x[:,:,0]).all(0);ap=z['ap'][:,h,y[:,None]];best=np.take_along_axis(ap[::-1],ap.argmax(-1)[...,None],axis=-1)[:,:,0];assert np.allclose(best,x[:,:,3]/100);no_joint=~(ap*100>x[::-1,:,0,None]).all(0).any(1)
 gain=(100*(a['x'][:,list(a['r']).index(32)].astype(float)-b['x'][0,:,5])).clip(0)
 for low,high in [(32,128),(128,512),(512,2048),(2048,8192),(8192,32875),(512,32875),(32,32875)]:
  ok=(r>low)&(r<=high);stat=lambda m:[100*m[ok].mean(),100*gain[ok&m].sum()/gain[ok].sum()];row=[k+1,low,high,ok.sum(),d[ok].mean(),oracle[ok].mean(),rand[ok].mean(),*ci((oracle-d)[ok],y[ok])[:3],*ci((oracle-rand)[ok],y[ok])[:3],*stat(never),*stat(no_joint)];rows.append(row);print(*row[:4],np.round(row[4:],2))
table(A/'reserve.csv',rows)
