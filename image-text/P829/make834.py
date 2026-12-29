from pathlib import Path
s=Path('../P808/p825.py').read_text();t=Path('model.txt').read_text();s=s.replace('@t.inference_mode()\ndef evaluate()',t+'\n@t.inference_mode()\ndef evaluate()');a=s.index('  names=');b=s.index('   if i%100',a)
s=s[:a]+'''  assert sha(Path('ref.bin'))==cache['ref'][0];ref=t.from_numpy(np.memmap('ref.bin',mode='c',dtype='<f4').reshape(-1,4,512)[:,1].copy()).cuda().reshape(83,16,2,512)
  B=T-T.mean(0);U=(90*(ref@T.T)).log_softmax(-1);A=moments(U,context(U,B),0);F=moments(U,t.zeros_like(U),0);del U,ref
  for i,(c,qs,vs) in enumerate(bucket):
   for k0 in (0,1):
    q,r=qs[k0],qs[1-k0];J=r.topk(32).indices;O=q.topk(32).indices;J=J[~t.isin(J,O)];u=q.log();assert u.isfinite().all();x=context(u,B);rows=[vs[k0]];sizes=[]
    def copy(idx):
     p=q.clone();p[idx]=r[idx];return (G@p).cpu()
    rows.append(copy(J))
    for prob in [impute(u,x,A)[1],impute(u,t.zeros_like(x),F)[1],u.clone()]:
     prob[O]=-1e9;h=t.isin(J,prob.topk(32).indices);sizes.append(int(h.sum()));rows.extend([copy(J[h]),copy(J[~h])])
    val=metrics.evaluate_batch([(row,c)for row in rows],labels,200 if k else 0,200);records.append([*val[:,0].tolist(),len(J),*sizes]);check.append(float((vs[k0]-(G@q).cpu()).abs().max()))
'''+s[b:];s=s.replace('p825.npz','p834.npz');compile(s,'p834.py','exec');Path('p834.py').write_text(s)
