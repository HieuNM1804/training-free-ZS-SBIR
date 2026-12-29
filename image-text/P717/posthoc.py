# P718, posthoc only. Exact class after replacing underscores by spaces. No aliases or backfilling. Never consumed in ranking. Compute on all rows before inspecting labels.
from tf_sbir.data import UNSEEN_CLASSES
Z={}
for key,x,prefix in [('q',Q[:,1],'0'),('p',P[:N,0],'6')]:
 Z[key]=t.stack([x@B[prefix+a].T for a in ['short','specific','generic','shuffle']],1)
# Prediction ends here. Evaluation metadata below.
L=np.load('labels.npz');classes=sorted(UNSEEN_CLASSES['sketchy_'+str(k+1)])
words=json.loads((root/'names718.json').read_text());ids=np.array([words.index(c.replace('_',' ')) if c.replace('_',' ') in words else -1 for c in classes]);out={}
for key,x in Z.items():
 labs=L[key];mask=ids[labs]>=0;ys=labs[mask];x=x[mask];c=t.as_tensor(ids[ys],device='cuda')[:,None,None].expand(-1,x.shape[1],1)
 true=x.gather(-1,c);r=(x>true).sum(-1)+1;pm=(90*x).softmax(-1);p=pm.gather(-1,c).squeeze(-1);margin=90*(true.squeeze(-1)-x.scatter(-1,c,-1).amax(-1));a=t.stack([(r==1).float(),(r<=5).float(),(r<=32).float(),p,margin,r.float()],2)
 out[key]=np.stack([a[ys==i].mean(0).cpu().numpy() for i in range(len(ids)) if ids[i]>=0]);out[key+'n']=np.array([(ys==i).sum() for i in range(len(ids)) if ids[i]>=0]);print(key,mask.sum(),flush=True)
np.savez_compressed('p718.npz',ids=ids,cls=classes,bank=hashfile(root/'ids717.npz'),**out);print('done')
