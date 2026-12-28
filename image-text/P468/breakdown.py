from audit import *
checks=[];rows=[]
for k in range(2):
 m,y,x=read(A.parent/f'P350/residual350a/{k}');f=np.load(A/f'{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];s=f['scores'][:,k,:].astype(float)*100;hit=f['hit'];d=s[:,1]-s[:,0];n=f['gain'];meta=json.loads((A/f'encoded{k}.json').read_text());assert all(meta[j]==m[j] for j in ['model','qsha','indices','nq','beta']) and np.array_equal(f['y'],y)
 assert abs(s[:,0]-x[:,1,0]).max()<1e-5 and np.array_equal(hit[:,4],hit[:,0]); assert np.all(n[:,0]<1e-4) and np.all(n[:,2]<1e-4)
 checks.append(dict(split=k+1,drift_max=n.max(0).tolist(),drift_median=np.median(n,0).tolist(),repeat_mean_abs_ap=abs(s[:,4]-s[:,0]).mean(),repeat_max_abs_ap=abs(s[:,4]-s[:,0]).max()))
 for tag,t in [('enter_after512',hit[:,1]&(r>512)),('enter',hit[:,1]&~hit[:,0]),('lost',hit[:,0]&~hit[:,1]),('stable',hit[:,0]==hit[:,1]),('still_in',hit[:,1]&hit[:,0]),('still_out',~hit[:,1]&~hit[:,0]),('all_after512',r>512)]:
  assert t.any();row=[k+1,tag,t.sum(),len(np.unique(y[t])),(d[t]>0).sum(),s[t,0].mean(),s[t,1].mean(),d[t].sum()/len(y),*ci(d*t,y)[1:3]];rows.append(row);print(*row[:5],np.round(row[5:],4))
 assert abs(sum(q[7] for q in rows if q[0]==k+1 and q[1] in ['enter','lost','stable'])-d.mean())<1e-7
print(checks);table(A/'breakdown.csv',[['split','group','count','classes','wins','DD','conserve','impact','lo','hi']]+rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
