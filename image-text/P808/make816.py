from pathlib import Path
s=Path('p815.py').read_text();a=s.index('  for c,src,ids in pairs:');b=s.index('   rows=list(vs)');s=s[:a]+'  bucket=[]\n'+s[a:b]+'''   bucket.append((c,qs,vs))
  w.stdin.close();assert w.wait()==0
  for i,(c,qs,vs) in enumerate(bucket):
   for j in (i,20*(i//20)+(i+1)%20):
    c2,u,s=bucket[j];assert c2==c;Q=t.stack([qs[0],u[1]]);a,b=Q.topk(32).indices;g=t.zeros(len(T),dtype=t.long,device='cuda');g[a]+=1;g[b]+=2
    parts=t.arange(4,device='cuda')[:,None]==g;mass=(parts.float()@Q.T);tv=parts.float()@(Q[1]-Q[0]).abs();rows=[vs[0]]
    for m in range(1,15):
     v=t.where(((1<<g)&m).bool(),Q[1],Q[0]);rows.append((G@v).cpu())
    rows.append(s[1]);check.append(float((mass.sum(0)-1).abs().max()));assert check[-1]<1e-5
    z=metrics.evaluate_batch([(row,c)for row in rows],labels,200 if k else 0,200);records.append([*z[:,0].tolist(),*mass.flatten().tolist(),*tv.tolist(),int(a[0]==b[0]),int(parts[3].sum())])
   if i%100==99:print(i+1,flush=True)
'''+s[s.index(' np.savez_compressed'):];s=s.replace('p815.npz','p816.npz');compile(s,'p816.py','exec');Path('p816.py').write_text(s)
