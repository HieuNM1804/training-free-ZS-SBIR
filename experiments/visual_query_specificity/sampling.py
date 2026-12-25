import re,hashlib
from collections import defaultdict
def select(ids):
    order=lambda s:hashlib.sha256(('P154'+s).encode()).digest()
    assert len(set(ids))==14179
    d=defaultdict(lambda:defaultdict(list))
    for i,x in enumerate(ids):d[x.split('/')[1]][re.sub(r'-\d+\.png$','',x)].append(i)
    assert len(d)==25
    ans=[]
    for cls in sorted(d):
        g=d[cls];sources=sorted([k for k in g if len(g[k])>=2],key=order)[:25]; assert len(sources)==25
        for k in sources:ans.extend(sorted(g[k],key=lambda i:order(ids[i]))[:2])
    assert len(set(ans))==1250
    return ans
