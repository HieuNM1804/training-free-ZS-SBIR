from audit import *
rows=[['split','cell','n','DD','method','gain','contribution','lower','upper','positive','negative']]
for k in range(2):
 z=np.load(A/f'{k}.npz');y=z['y'];w=np.load(A.parent/f'P301/{k}.npz')['w'][y];hp=(z['h'].astype('i4')==w[None,:,None]).any(-1);u,v=hp[0],hp[2];x=z['ap'].astype('f8')*100;d=x[2]-x[0];n=len(d);m=w<0
 groups=dict(missing=m,enter=v&~u,leave=u&~v,keep=u&v,out=~(u|v|m));assert (sum(g.astype(int) for g in groups.values())==1).all()
 for a,g in groups.items():
  vals=d*g;row=[k+1,a,g.sum(),x[0,g].mean(),x[2,g].mean(),d[g].mean(),*ci(vals,y)[:3],np.maximum(vals,0).mean(),np.minimum(vals,0).mean()];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
 assert abs(sum(i[6] for i in rows[-5:])-d.mean())<1e-8
 for tag,g in [('covered',~m),('deep',np.load(A.parent/f'P289/{k}/rank289.npz')['q']>512)]:print(tag,g.sum(),np.round(ci(d[g],y[g])[:5],3))
table(A/'accounting.csv',rows)
