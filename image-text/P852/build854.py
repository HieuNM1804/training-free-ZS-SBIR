from pathlib import Path
s=Path('p853.py').read_text();s=s[:s.index('  prob=(90*')]+'''  def probs(n):return (90*(R[:n,0]@q)).softmax(-1)
  def calc(p,n):
   w=p[:n] if len(p)>=n else t.cat([p,p[:1].expand(n-len(p),-1)])
   return t.cat((t.bmm(G[:n],w.unsqueeze(-1)).squeeze(-1)[0],w[0]))
  a=probs(9);b=probs(25)
  return t.stack([calc(a,9),calc(b,25),calc(a,25),calc(b,9)]).cpu().numpy().tobytes()
'''+s[s.index(' score(t.ones'):];s=s.replace('ph=G.argmax','m=4;ph=G[:4].argmax');Path('p854.py').write_text(s)
