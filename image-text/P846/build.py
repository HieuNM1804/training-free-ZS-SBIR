from pathlib import Path
s=Path('../P829/p836b.py').read_text();u=Path('../P630/experiments/one_sketch/abd.py').read_text();u=u[u.index('from torch.nn'):u.index('    return t.stack([route,native')].replace('def encode','def extract')
u+='''    return native[0],natural[0].softmax(-1),table[0],W
'''
z=s[:s.index(' P=t.from_numpy')].replace('from experiments.one_sketch.abd import encode','from experiments.one_sketch.paths import center\n'+u)
z+=''' shifts=t.tensor(np.random.default_rng(42).integers(49,size=(12,1)),device='cuda');row=t.arange(12,device='cuda')[:,None];col=(t.arange(49,device='cuda')+shifts)%49
 def score(raw):
  q,a,v,W=extract(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
  logits,J=(T@q).topk(256);d=T[J]-logits[:,None]*q
  D=center((d@V.proj.T)*V.ln_post.weight)@W
  L=(v-v.mean(1,keepdim=True))@D.view(256,12,64).permute(1,2,0);L=L*a[:,:,None];e=L.square().sum((0,1));agree=lambda x:x.sum(0).square().sum(0)/e.clamp_min(1.e-24)-1
  return t.stack([J.float(),logits,agree(L),agree(L[row,col]),e,L.sum((0,1))]).cpu().contiguous().numpy().tobytes()
'''+s[s.index(' score(t.ones'):s.index('def context')]+s[s.index('@t.inference_mode()\ndef evaluate'):s.index('  w.stdin.write(P.tobytes')]
z+='''  info=json.loads(w.stdout.readline());assert info['sha']==cache['sha'];records=[]
  for i,(c,src,ids) in enumerate(pairs):
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();records.append(np.frombuffer(w.stdout.read(4*6*256),'<f4').reshape(6,256))
   if i%100==99:print(i+1,flush=True)
  w.stdin.close();assert w.wait()==0
 r=np.stack(records);assert np.isfinite(r).all()
 np.savez_compressed('p846.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],words=r[:,0].astype('uint16'),stats=r[:,1:].astype('float16'),info=json.dumps(info),code=sha(Path(__file__)));print('done')
'''+s[s.index("if __name__"):]
Path('p846.py').write_text(z)
