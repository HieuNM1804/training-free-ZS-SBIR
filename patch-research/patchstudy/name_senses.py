"""Independent post-score audit. No WordNet files or individual images are saved."""
import hashlib,io,json,zipfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
URL='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip'
ARCHIVE='cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
INDEX='a490d99d93d017bf4822fe2f0ffa51fd73911ce271dc7535fade21f8814b5a04'
EXCLUDE=('ray','bat','mouse')


def load_index():
    raw=urlopen(URL,timeout=25).read()
    assert hashlib.sha256(raw).hexdigest()==ARCHIVE
    data=zipfile.ZipFile(io.BytesIO(raw)).read('wordnet/index.noun')
    assert hashlib.sha256(data).hexdigest()==INDEX
    rows=[x.split() for x in data.decode('ascii').splitlines() if x and not x.startswith(' ')]
    assert all(row[1]=='n' for row in rows)
    return {x[0]:int(x[2]) for x in rows}


def centered(x):return x-x.mean(-1,keepdims=True)


def projection(a,b):
    ab=(a*b).sum(-1,keepdims=True)
    return a-b*ab/(b*b).sum(-1,keepdims=True).clip(1.e-14)


def spearman(x,y,b=None):
    if b is not None:x,y=projection(x,b),projection(y,b)
    xx=np.sqrt((x*x).sum(1))
    yy=np.sqrt((y*y).sum(1))
    mask=(xx>1.e-10)&(yy>1.e-10)
    z=(x[mask]*y[mask]).sum(1)/(xx[mask]*yy[mask])
    assert mask[0] and len(z)>9900
    return [float(z[0]),*np.quantile(z[1:],[.025,.975]).tolist(),int(len(z)-1)]


def correlation(data):
    a=np.array(list(data.values()))
    boot=np.random.default_rng(42).integers(len(a),size=(10000,len(a)))
    sample=np.concatenate((a[None],a[boot]))
    s,b,g,r,d=[centered(rankdata(x,axis=1,method='average')) for x in sample.transpose(2,0,1)]
    return dict(n=len(a),base=spearman(s,b),effects={k:dict(count=spearman(s,v),
          initial=spearman(b,v),adjusted=spearman(s,v,b)) for k,v in [('all',g),('removed',r),('by_name',d)]})


def run(j,wn):
    raw=(ROOT/('name_removal_'+j+'.json')).read_bytes()
    x=json.loads(raw)['audit']['category']
    rows={k:[wn[k],z['all']['base'],z['all']['gain'],z['removed']['gain'],z['by_name']['gain']]
           for k,z in x.items() if z['mapped'] and k in wn}
    reduced={k:v for k,v in rows.items() if k not in EXCLUDE}
    out=dict(rows=rows,unavailable=[k for k in x if k not in rows],
             input_sha=hashlib.sha256(raw).hexdigest(),full=correlation(rows),rest=correlation(reduced))
    print(j,out['unavailable'],out['full']['effects']['all']['count'],out['rest']['effects']['all']['adjusted'])
    return out


if __name__=='__main__':
    wn=load_index()
    out={j:run(j,wn) for j in '12'}
    out.update(url=URL,sha=ARCHIVE,index=INDEX,keys=['synset_count','baseline','gain','gain_removed','difference'],
               omitted=EXCLUDE,seed=42)
    (ROOT/'name_senses.json').write_bytes((json.dumps(out,indent=2,allow_nan=False)+'\n').encode('utf8'))
