from pathlib import Path
s=Path('../P808/p813.py').read_text();v=Path('../P846/p846.py').read_text();s=v[:v.index('    return native[0]')].replace('def extract','def encode')+'''    a=natural[0].softmax(-1);q=native[0]
    def unit(a):
        d=message(((a-1/49).unsqueeze(1)@table[0]).flatten())
        return F.normalize(d-(q@d)*q,dim=0)
    return route[0],q,unit(a),unit(a.roll(1,1))

from tf_sbir import metrics
'''+s[s.index('root='):s.index('def edges()')]+s[s.index('@t.inference_mode()\ndef worker'):s.index(' perm=t.rand')]+''' def score(raw):
  dd,q,u,b=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
  x=T@q;y=T@u
  def arc(y):return t.where((x>0)&(y>0),(x*x+y*y).sqrt(),t.maximum(x,y))
  m=arc(y);p=post(q);orig=p.sort(descending=True).values
  rows=[post(dd),p,(90*m).softmax(0),(90*arc(-y)).softmax(0),post(u),(90*arc(T@b)).softmax(0),t.zeros_like(p).scatter_(0,m.argsort(descending=True,stable=True),orig)]
  tops=t.stack([r.topk(32).indices for r in rows]);checks=[(u@q).abs(),(b@q).abs()]
'''+s[s.index('  return t.cat([*[G@r'):]
Path('p849.py').write_text(s)
