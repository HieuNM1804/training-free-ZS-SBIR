from pathlib import Path
s=Path('report816.py').read_text();a=s.index(' z=np.load');b=s.index(' def boot');s=s[:a]+''' z=np.load(f'p817{k}.npz');b=np.load(f'p816{k}.npz');assert z['code']==hashlib.sha256(Path('p817.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','src','ids','proof','detail'));y=z['y'];n=y.max()+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));a=z['detail'].reshape(len(y),2,-1);f=z['fap'].reshape(len(y),2,2,16).astype(float)*100;print('sizes',z['sizes'].sum(1),'n',len(y));assert z['sizes'].sum()==len(z['side']) and z['sizes'].min()>0 and z['checks'].max()<1e-5
'''+s[b:];a=s.index('  v=100');b=s.index('  for name,x in');s=s[:a]+'''  v=f[:,j];d=v[:,:,15]-v[:,:,0];tv=a[:,j,24:28];S=np.zeros((*d.shape,4))
  for p in itertools.permutations(range(4)):
   i=0
   for t in p:
    h=i+(1<<t);S[:,:,t]+=(v[:,:,h]-v[:,:,i])/24;i=h
  assert np.allclose(S.sum(-1),d);s=S[:,:,2]-S[:,:,1];high,low,hi,lo=[],[],[],[]
  for t in (0,1):
   m=np.arange(len(y));sg=np.sign(d[:,1-t]);win=1+(sg>0).astype(int);lose=3-win;h=sg*S[m,t,win];l=sg*S[m,t,lose];assert np.allclose(h-l,s[:,t]*abs(sg));high.append(h);low.append(l);hi.append(tv[m,win]*abs(sg));lo.append(tv[m,lose]*abs(sg))
  high,low,hi,lo=[np.mean(q,axis=0)for q in (high,low,hi,lo)];gap=(d*np.sign(d[:,::-1])).mean(1);g.append(high-low);boot(tag,'signed_consistency',np.sign(d[:,0]*d[:,1]));boot(tag,'ties',(d==0).mean(1));boot(tag,'orientation_free',s.mean(1))
'''+s[b:];s=s.replace('separate816','cross817');Path('report817.py').write_text(s)
