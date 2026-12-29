f=np.load('fresh.npz');assert str(f['h'])==hashfile(Path('q720.bin')) and f['overlap']==0 and not set(f['idx'])&set(idx)
q2=t.from_numpy(np.memmap('q720.bin',mode='c',dtype='<f4').reshape(-1,4,512)).cuda();assert len(q2)==len(f['idx'])
def make(c):
 out=U.clone()
 for j,l in enumerate(c):
  if l:
   for side in (0,1):
    if (l-1)%3 in (side,2):out[side,I[j]]=X[j,side,(l+2)//3]
 return out
banks=[U,V];names=['short','old601'];specs=[('own',[c[0]for c in choices]),('global',[c[1]for c in choices])]
for name,s in specs+[(m,[j*3]*19)for j,m in enumerate(['old','part','spatial','last','group'],1)]:banks.append(make(s));names.append(name)
for name,s in specs+[('old',[3]*19)]:
 for h,v in enumerate(s):banks.append(make([v if i==h else 0 for i in range(19)]));names.append(name+str(h))
R=t.stack(banks);assert R.shape==(66,2,601,512)
H=t.stack([(90*(P[:,0]@r[1].T)).softmax(-1)for r in R]);assert H.isfinite().all();L2=labs.cuda();rank=t.arange(1,cut+1,device='cuda');checks=[];t0=time.time()
print('locked',freeze,flush=True)
def test(qs,labels,nb):
 aps=[];hits=[];qids=[]
 for j,q in enumerate(qs[:,1]):
  a=(90*(R[:nb,0]@q)).softmax(-1);s=t.bmm(H[:nb],a.unsqueeze(-1)).squeeze(-1)
  qids.append(a.argmax(-1))
  top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices
  hit=(L2[top]==int(labels[j])).float();ap=(hit*hit.cumsum(1)/rank).sum(1)/hit.sum(1).clamp_min(1)
  aps.append(ap);hits.append(hit[:,:200].sum(1))
  if j in (0,len(qs)-1):
   z=metrics.evaluate_batch([(row,int(labels[j]))for row in s.cpu()],labs,200 if k else 0,200);checks.append(float(abs(z[:,0]-ap.cpu()).max()));assert abs(200*z[:,1]-hits[-1].cpu()).max()<.01
  if j%500==0:print(nb,j,round(time.time()-t0,2),flush=True)
 return [t.stack(x).cpu().numpy() for x in [aps,hits,qids]]
a,b,c=test(Q,y,9);d,e,g=test(q2,f['y'],len(R));assert np.isfinite(d).all() and max(checks)<.002
# Score evaluation is complete. Summarize per-source outputs for posthoc analyses, including retrieval counts.
ph=H.argmax(-1).cpu().numpy();lab=L['p'];ncls=len(f['classes']);ids=np.arange(601);photo_top1=np.stack([np.stack([np.bincount(row[lab==j],minlength=601)for row in ph])for j in range(ncls)]).astype('u2')
np.savez_compressed('p721.npz',pilot=a,idx=f['idx'],y=f['y'],q=g.astype('u2'),p=photo_top1,ap=d,hits=e.astype('u1'),names=names,checks=checks,freeze=freeze,bank=hashfile(root/'ids720.npz'),qhash=str(f['h']),model=hashfile(ck));print('done')
