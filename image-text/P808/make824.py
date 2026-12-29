from pathlib import Path
s=Path('p816.py').read_text().split('  for i,(c,qs,vs)')[0]+'''  rng=np.random.default_rng(42)
  for i,(c,qs,vs) in enumerate(bucket):
   for k0 in (0,1):
    q,r=qs[k0],qs[1-k0];cl,rs,_=bucket[(i+20)%len(bucket)];assert cl!=c;w=rs[1-k0];top=lambda a:a.topk(32).indices;only=lambda a:top(a)[~t.isin(top(a),top(q))];J=only(r);O=only(w);u=q.clone();u[J]=r[J];v=q.clone();v[O]=w[O];sh=u.clone();sh[J]=u[J[rng.permutation(len(J))]]
    ix=q.argsort(descending=True,stable=True);order=ix.cpu().numpy();h=order.argsort();ban=set(order[:32])|set(J.tolist());A=[]
    for j in J.tolist():
     a=h[j]
     for d in range(1,len(q)):
      dst=next((order[x]for x in (a+d,a-d)if 32<=x<len(q)and order[x]not in ban),None)
      if dst is not None:break
     A.append(dst);ban.add(dst)
    B=t.tensor(A,dtype=t.long,device='cuda');nb=u.clone();nb[J]=u[B];nb[B]=u[J];assert t.equal(u.sort().values,sh.sort().values) and t.equal(u.sort().values,nb.sort().values)
    rows=[vs[k0]]+[(G@x).cpu()for x in (u,sh,nb,v,u/u.sum())];val=metrics.evaluate_batch([(row,c)for row in rows],labels,200 if k else 0,200);records.append([*val[:,0].tolist(),len(J),float(u.sum()),float((q[B]-q[J]).abs().sum())]);check.append(float((vs[k0]-(G@q).cpu()).abs().max()))
   if i%100==99:print(i+1,flush=True)
''';t=Path('p816.py').read_text();s+=t[t.index(' np.savez_compressed'):].replace('p816.npz','p824.npz');compile(s,'p824.py','exec');Path('p824.py').write_text(s)
