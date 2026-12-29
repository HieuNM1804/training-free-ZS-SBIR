# P719, diagnostic after P718. Holding images fixed, split exact-name margin change into target and strongest rival relative to mean of other names. Report averages over all eligible images, not selected flips. Selection on flips is descriptive only. No inference. No model changes. Difference of modality effects paired by class. 10000 draws, seed 42.
for key,x in Z.items():
 labs=L[key];mask=ids[labs]>=0;ys=labs[mask];x=x[mask,:2].double()*90;c=t.as_tensor(ids[ys],device='cuda')[:,None,None].expand(-1,2,1)
 true=x.gather(-1,c).squeeze(-1);mu=(x.sum(-1)-true)/600
 assert t.isfinite(true).all();rival,j=x.scatter(-1,c,-1000).max(-1);gap=true-rival
 win=gap>0;loss=win[:,0]&~win[:,1];gain=~win[:,0]&win[:,1];d=lambda a:a[:,1]-a[:,0]
 a=t.stack([d(true-mu),d(rival-mu),d(gap),loss.double(),gain.double(),(j[:,0]!=j[:,1]).double(),d(true),d(rival)],1);assert (a[:,0]-a[:,1]-a[:,2]).abs().max()<1e-9
 out[key+'d']=np.stack([a[ys==i].mean(0).cpu().numpy() for i in range(len(ids)) if ids[i]>=0]);out[key+'rival']=np.stack([t.bincount(j[loss & t.as_tensor(ys==i,device='cuda'),1],minlength=601).cpu().numpy()for i in range(len(ids)) if ids[i]>=0]);out[key+'n']=np.array([(ys==i).sum()for i in range(len(ids)) if ids[i]>=0]);print(key,mask.sum(),flush=True)
np.savez_compressed('p719.npz',ids=ids,cls=classes,bank=hashfile(root/'ids717.npz'),**out);print('done')
