from pathlib import Path
import numpy as np,hashlib,json
root=Path('/content/fp80_b32/patchstudy');log=(root/'profile49.log').read_text()
rows=[];maps=[];tests=[];about=[]
for j in '12':
 path=root/f'profile49_{j}.npz'
 if not path.exists():continue
 digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest in log
 z=np.load(path);ap=z['ap'].astype(float);fp=ap[:,0];p=ap[:,1:];mx=p.max(1);wins=p==mx[:,None];nw=wins.sum(1);wt=wins/nw[:,None];gain=mx-fp
 a,ink,c,norm,h5,h1,hidden=z['x'].transpose(1,0,2).astype(float);N=len(mx);classes,g=np.unique(z['y'],return_inverse=True);K=len(classes)
 W=np.random.default_rng(42).multinomial(K,np.ones(K)/K,10000)
 i=np.arange(49);dist=np.maximum(abs(i//7-3),abs(i%7-3));center=dist<=1;inner=dist<=2
 def rank(x):return (-x).argsort(1,kind='stable').argsort(1)+1
 ra=rank(a);ri=rank(ink);rc=rank(c);rn=rank(norm);sk=lambda m:(m*wt).sum(1)
 about.append([j,N,(nw>1).sum(),(gain>0).sum(),(gain>=10).sum(),fp.mean(),mx.mean(),np.maximum(mx,fp).mean(),digest])
 feat={'center_1':dist==0,'center_9':center,'inner_25':inner,'rim':~inner,'white':ink<.001,'has_ink':ink>=.001,'ink_fraction':ink,'ink_max':ri==1,'ink_top5':ri<=5,'att_max':ra==1,'att_top5':ra<=5,'att_top12':ra<=12,'att_top24':ra<=24,'cosine':c,'cos_max':rc==1,'cos_top5':rc<=5,'heads_top1':h1,'heads_top5':h5,'no_head_top1':h1==0,'no_head_top5':h5==0,'norm':norm,'norm_top5':rn<=5,'hidden_norm':hidden,'att':a,'att_rank':ra,'ink_rank':ri,'cos_rank':rc,'ink_and_top5':(ink>=.001)&(ra<=5)}
 for tag,mask in [('all',np.ones(N,bool)),('win',gain>0),('gain10',gain>=10),('strict10',(gain>=10)&(nw==1)),('strict',nw==1)]:
  den=mask.sum();top=ra==1
  for key,x in feat.items():
   u=np.broadcast_to(x,p.shape);rows.append([j,tag,den,key,sk(u)[mask].mean(),u[mask].mean(),u[mask&True][top[mask]].mean()])
  maps.append([j,tag,*wt[mask].mean(0).tolist()])
 for tag,mask in [('strict5',(nw==1)&(sk(ra)<=5)),('gain10top5',(nw==1)&(sk(ra)<=5)&(gain>=10)),('gain10top12',(nw==1)&(sk(ra)<=12)&(gain>=10))]:
  m=12 if tag.endswith('12') else 5
  other=(ra<=m)&~wins
  for name in ['ink_fraction','has_ink','cosine','att','heads_top5','heads_top1','norm','hidden_norm','center_9','rim','ink_top5','cos_top5']:
   u=np.broadcast_to(feat[name],p.shape);chosen=sk(u)[mask];avg=((u*other).sum(1)/(m-1))[mask];diff=chosen-avg
   count=np.bincount(g[mask],minlength=K);sums=np.bincount(g[mask],weights=diff,minlength=K);ci=np.quantile((W@sums)/(W@count),[.025,.975]);AUC=(((u<sk(u)[:,None])+.5*(u==sk(u)[:,None]))*other).sum(1)[mask]/(m-1)
   tests.append([j,tag,len(chosen),name,chosen.mean(),avg.mean(),diff.mean(),*ci,(sums>0).sum(),K,AUC.mean()])
for name,obj in [('about',about),('rows',rows),('maps',maps),('tests',tests)]:
 print('RESULT_'+name,json.dumps(obj,default=lambda x:x.item(),separators=(',',':')))
