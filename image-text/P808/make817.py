from pathlib import Path
s=Path('p816.py').read_text().replace('p816.npz','p817.npz');s=s.replace('  for i,(c,qs,vs) in enumerate(bucket):', '''  side=t.tensor([hashlib.sha256(b'p817:'+x.tobytes()).digest()[0]%2 for x in P[:,0]],dtype=t.long)
  folds=[(side==l).nonzero().flatten() for l in range(2)];sizes=t.stack([t.bincount(labels[ii].long(),minlength=len(C))for ii in folds]);assert sizes.min()>0 and sizes.sum()==N
  print('folds',sizes.sum(1).tolist(),flush=True);foldsout=[]
  for i,(c,qs,vs) in enumerate(bucket):''');s=s.replace('    z=metrics.evaluate_batch', '''    foldsout.append([metrics.evaluate_batch([(r[ii],c)for r in rows],labels[ii],200 if k else 0,200)[:,0].tolist()for ii in folds])
    z=metrics.evaluate_batch''').replace('detail=records,','detail=records,fap=np.array(foldsout,dtype=np.float32),side=side.numpy(),sizes=sizes.numpy(),');compile(s,'p817.py','exec');Path('p817.py').write_text(s)
