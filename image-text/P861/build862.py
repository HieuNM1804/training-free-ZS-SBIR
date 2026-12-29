from pathlib import Path
s=Path('p861.py').read_text();s=s[:s.index(' buf=sys.stdin')]+''' def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
 G=t.empty(N,len(T),device='cuda')
 def score(x):
  q=read(x)[0,1];a=90*(q.repeat(4,1)@T.T);a[3,wid]=90*(q@u);r=a.softmax(1);return t.cat([r@G.T,r[:,wid:wid+1]],1)[2:].cpu().numpy().tobytes()
 read(t.ones(8,224,224,3,dtype=t.uint8));G.zero_();score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(m=m,sha=CHECKPOINT_SHA,guard=restrict())),flush=True);out=sys.stdout.buffer
 for i in range(0,N,8):
  h=(90*(read(receive(8*PIXELS))[:,0].contiguous()@T.T)).softmax(1);G[i:i+8]=h[:min(8,N-i)]
 out.write(G[:,wid].contiguous().cpu().numpy().tobytes());out.flush()
'''+s[s.index(' while sys.stdin'):]
s=s.replace('  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());', '''  from experiments.one_sketch.evaluate import Photos
  photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N;h=hashlib.sha256();info=json.loads(w.stdout.readline());print(info,flush=True)
  for x in data.threaded_batches(Photos(photos),8,3,False):
   a=x.numpy().tobytes();h.update(a);w.stdin.write(a if len(x)==8 else a*2)
  w.stdin.flush();assert h.hexdigest()==meta['gallery'];''').replace('p861.npz','p862.npz');Path('p862.py').write_text(s)
