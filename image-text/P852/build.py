from pathlib import Path
p=Path('../P805/p805.py').read_text();s=Path('init.txt').read_text()+p[p.index('from pathlib'):p.index(' X=embed(')]
s+=''' X=embed(t.tensor(arr,device='cuda')).view(3,2,4,512)
 U=t.stack([B['0short'],B['6short']]);R=[U]
 for i,wid in enumerate(I):
  for h in (0,1):
   for j in range(4):
    a=U.clone();a[h,wid]=X[i,h,j];R.append(a)
'''+p[p.index(' R=t.stack(R)'):p.index('   if choices is not None:')]+p[p.index('   if j in (0,len(y)'):]
s=s.replace("f=np.load('fresh.npz')","f=np.load('rows852.npz')").replace("(meta['idx'],L['q']) if choices is None else ",'');s=s[:s.index('prob=np.array(pr')]+"prob=np.array(pr,dtype='f4'),"+s[s.index('top=np.array(top'):]
compile(s,'p852.py','exec');Path('p852.py').write_text(s)
