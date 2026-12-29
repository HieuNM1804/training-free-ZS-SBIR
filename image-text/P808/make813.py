from pathlib import Path
s=Path('../P797/p802.py').read_text();a=s.index('    avg=table');b=s.index('@t.inference_mode()',a)
s=s[:a]+'''    mu=pool(natural,table)
    y=u[0]+F.linear(mu+bv,W,att.out_proj.bias);y=y+b.mlp(b.ln_2(y))
    C=(A.unsqueeze(-1)*(table-mu.view(1,12,1,64))).transpose(1,2).reshape(49,768)
    scale=(center(y).square().mean()+v.ln_post.eps).sqrt()*(v.ln_post(y)@v.proj).norm()
    D=(center(F.linear(C,W))*v.ln_post.weight)@v.proj/scale
    return route[0],native[0],D

'''+s[b:];a=s.index(';idx=t.arange(49)');b=s.index(' score(t.ones',a)
s=s[:a]+'''
 perm=t.rand((49,len(T)),generator=t.Generator().manual_seed(42)).argsort(0).cuda()
 def score(raw):
  dd,q,D=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
  L=90*(q@T.T);Z=90*(D@T.T);p=L.softmax(0);orig=p.sort(descending=True).values
  def margin(z):
   a=L-z;return (a-a.amax(1,keepdim=True)).amin(0)
  m=margin(Z);checks=[D.sum(0).abs().max(),(margin(Z.flip(0))-m).abs().max()]
  rows=[post(dd),p]
  for logits in [m,margin(Z.gather(0,perm)),L-Z.amax(0),margin(-Z)]:
   j=logits.argsort(descending=True,stable=True);rows.append(t.zeros_like(p).scatter_(0,j,orig))
  rows.append(m.softmax(0));tops=t.stack([r.topk(32).indices for r in rows]);assert t.equal(rows[2].sort(descending=True).values,orig)
  return t.cat([*[G@r for r in rows],tops.flatten().float(),t.stack(checks)]).contiguous().cpu().numpy().tobytes()
'''+s[b:];s=s.replace('7*N+2','7*N+226').replace('r=z[:-2].view(7,N);checks.append(z[-2:].numpy())','r=z[:7*N].view(7,N);checks.append(z[-226:].numpy())');compile(s,'p813.py','exec');Path('p813.py').write_text(s)
