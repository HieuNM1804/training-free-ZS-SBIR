from report import *
for j in range(22):
 logs=json.loads(remote("print(json.dumps([[(p/'log').read_text()[-360:],(p/'pairs.json').exists()]for p in [Path('/kaggle/working/cause236t')/str(k)for k in (0,1)]]))"));print(time.ctime(),[x[0][-75:] for x in logs],flush=True)
 if any('Error' in t for t,_ in logs):print(logs);break
 if all(ok for _,ok in logs):break
 time.sleep(12)
wd=words()
for k,(_,ok) in enumerate(logs):
 if not ok:continue
 p=R/str(k);get(f'/kaggle/working/cause236t/{k}/pairs.json',p/'pairs.json');rows=readj(p/'pairs.json');n,y,x,h,v,ids,t=read(k);assert len(rows)==int(((x[:,6,4]==0)|(x[:,17,4]==0)).sum());abc=[]
 for a in rows:
  assert np.allclose(a['dot'],a['qnorm']*np.array(a['norm'])*a['cos'],rtol=3e-6,atol=1e-10)
  if x[a['i'],6,4]>0:continue
  abc.append(a)
 g=np.array([a['cos'][0]<a['cos'][1]for a in abc]);print('Valid',k,len(abc),sum(a['same']for a in abc));f=[(a['cls'],a['winner'],a['rank'],a['cos_rank'],a['dot'],a['cos'],a['norm'],[wd[t[0]]for t in a['ids']],[t[0] for t in a['share']])for a in abc if a['i'] in [pair[k]['i']for pair in readj(R/'flip.json')]];print(f)
 z=dict(n=len(abc),reversed=int(g.sum()),same=int(sum(a['same']for a in abc)),rank200=int(sum(a['rank']>200 for a in abc)),rerank200=int(sum(a['rerank']<=200 for a in abc)),cos200=int(sum(a['cos_rank']<=200 for a in abc)),large_norm=int(sum(a['norm'][0]>a['norm'][1]for a in abc)),winning_one=int(sum(a['share'][0][0]>.5 for a in abc)),win=float(np.median([a['share'][0][0]for a in abc])),pos=float(np.median([a['share'][1][0]for a in abc])),example=f);(p/'explain.json').write_text(json.dumps(z,indent=1));print(z)
