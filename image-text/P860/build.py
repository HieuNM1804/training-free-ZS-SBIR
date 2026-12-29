from pathlib import Path
s=Path('../P857/p857.py').read_text();s=s.replace('  return t.cat((s,prob),1).contiguous()', '  return t.cat((s,prob),1)[[0,1 if k==0 else 19]].contiguous()').replace('ph=G.argmax(-1).short().cpu()', 'ph=G[0,:,I[0 if k==0 else 2]].contiguous().cpu()');s=s[:s.index(' idx=list(range(len(paths)))')]+''' names=[('parrot','chicken'),('window','door')][k];idx=[i for i,p in enumerate(paths) if p.parent.name in names];u={v:j for j,v in enumerate(sorted(set(map(src,idx))))};grp=np.array([u[src(i)] for i in idx]);y=np.array([C.index(paths[i].parent.name) for i in idx]);cut=200 if k else N
'''+s[s.index(' with sp.Popen'):s.index("M=info['m']")]+'''M=2;g=np.frombuffer(w.stdout.read(N*4),'<f4').astype(float);ss=[];p=[];tic=time.time()
  for j,i in enumerate(idx):
   w.stdin.write(b'Q'+pixels(paths[i]).tobytes());w.stdin.flush();r=np.frombuffer(w.stdout.read(M*(N+601)*4),'<f4').reshape(M,N+601);ss.append(r[:,:N]);p.append(r[:,N+I[0 if k==0 else 2]])
   if j%250==0:print(j,round(time.time()-tic,2),flush=True)
  w.stdin.close();assert w.wait()==0
 p=np.stack(p).astype(float);d=np.diff(np.log(p)-np.log1p(-p),axis=1).ravel();b=np.zeros_like(d)
 for side in (0,1):
  b[grp%2==side]=np.mean([d[(grp%2!=side)&(y==c)].mean()for c in np.unique(y)])
 aps=[];err=[]
 for j,r in enumerate(ss):
  def at(x):
   t0=np.exp(x)-1;v=p[j,0]*t0;return (r[0].astype(float)+v*g)/(1+v)
  err.append(abs(at(d[j])-r[1]).max());rows=[*r,at(b[j]),at(d[j]-b[j]),at(d[j])];s=t.tensor(np.stack(rows),dtype=t.float32);aps.append(metrics.evaluate_batch([(row,int(y[j])) for row in s],labs,200 if k else 0,200)[:,0].numpy())
 np.savez_compressed('p860.npz',grp=grp,idx=idx,y=y,b=b,d=d,ap=aps,err=err,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
'''+s[s.index("if __name__"):];compile(s,'p860.py','exec');Path('p860.py').write_text(s)
