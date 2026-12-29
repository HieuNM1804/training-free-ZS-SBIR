bs=[U]
for i,(idx,name) in enumerate(definitions):
 for x in control[i]:
  b=U.clone();b[1-i,idx]=x;bs.append(b)
R=t.stack(bs);G=t.stack([(90*(P[:,0]@r[1].T)).softmax(-1)for r in R]);res=[];ch=[];labels=f['y']
for j,q in enumerate(q2[:,1]):
 a=(90*(R[:,0]@q)).softmax(-1);s=t.bmm(G,a.unsqueeze(-1)).squeeze(-1).cpu();v=evaluate(s,int(labels[j]));res.append(v.numpy())
 if j in (0,len(labels)-1):
  z=metrics.evaluate_batch([(row,int(labels[j]))for row in s],labs,200 if k else 0,200);ch.append(float(abs(z[:,0]-v[0]).max()))
 if j%500==0:print(j,flush=True)
res=np.stack(res);assert np.isfinite(res).all()and max(ch)<.00005
np.savez_compressed('p723.npz',ap=res[:,0],hits=res[:,1].astype('u1'),checks=ch,idx=f['idx'],labels=labels,freeze=freeze,model=cache['sha']);print('done')
