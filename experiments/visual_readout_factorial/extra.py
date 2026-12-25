"""Secondary contrast. Report uncertainty after observing the maximum."""
from report import load,Bootstrap,write

def audit():
    meta,z=load();bs=Bootstrap(z['class_ids']);assert meta['modes'][21]=='RFPonRoute' and meta['modes'][25]=='Best201'
    out={}
    for i in [0,1,4,5,23,25]:
        def diff(x):return bs.ci(bs.total(x[:,21].astype(float)-x[:,i]))
        out[meta['modes'][i]]={k:diff(z[k].astype(float)*(1 if k=='hits200'else 100))for k in ['ap_all','ap200','hits200',*meta['fields'][-4:]]}
        for j,ix in [(3,1),(5,0),(7,2)]:out[meta['modes'][i]][str(j)]=diff(z['path_data'][:,j,:,ix]*(1 if j==5 else 100))
    write('effects.json',out)
if __name__=='__main__':audit()
