from pathlib import Path
s=Path('../P805/p806.py').read_text();s=s[:s.index(' R=[U,L]')]+''' R=[U]
 for j in (2,3,6):
  for l in [3,5,2,1]:
   a=U.clone();a[1,I[j]]=X[j,1,l];R.append(a)
'''+s[s.index(' R=t.stack'):]
s=s.replace('N*512*4','(N+1328)*512*4').replace('reshape(N,512)','reshape(N+1328,512)')
a=s.index(' G=t.stack');b=s.index(' while sys.stdin',a)
s=s[:a]+''' col=t.tensor([I[j] for j in (2,3,6)],device='cuda');g=90*(P@U[1].T);a0=g.softmax(-1);xs=[];other=[];dr=[]
 for h,i in enumerate(col):
  z=g.clone();z[:,i]=-t.inf;other.append(z[:N].softmax(-1));off=z.logsumexp(-1);xs.append(g[:N,i]-off[:N]);delta=90*(P@(R[1+h*4:5+h*4,1,i]-U[1,i]).T)
  xs.extend((xs[-1][:,None]+delta[:N]).T);dr.append(delta[N:].double().mean(0))
 x=t.stack(xs);O=t.cat(other+[a0[:N]]);d=t.stack(dr);G=t.stack([(90*(P[:N]@r[1].T)).softmax(-1)for r in R]);del P,g,delta,a0
 def score(x):
  q=encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)[0,1];q=(90*(U[0]@q)).softmax(-1)
  return t.cat([(G@q).flatten(),O@q,q[col]]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(m=m,sha=CHECKPOINT_SHA,guard=restrict(),shift=d.tolist())),flush=True);out=sys.stdout.buffer;out.write(x.cpu().numpy().tobytes());out.flush()
'''+s[b:];s=s.replace('[:N,0]','[:,0]');s=s[:s.index('M=info')]+Path('audit.txt').read_text();compile(s,'p808.py','exec');Path('p808.py').write_text(s)
