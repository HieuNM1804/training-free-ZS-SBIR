"""Secondary paired interaction. No use by feature extraction or selection."""
from report import load,Bootstrap,write,np

def interaction():
    m,z=load()
    bs=Bootstrap(z['class_ids'])
    assert m['modes'][5:13]==['Root','Unit','RootUnit','UnitRoot','RootFP','UnitFP','RootUnitFP','UnitRootFP']
    effects={}
    for name,w in dict(sketch_given_root={8:1,5:-1,12:-1,9:1},
                       sketch_given_unit={6:1,7:-1,10:-1,11:1},
                       both={6:1,5:-1,10:-1,9:1},
                       root_route_change={9:1,5:-1},
                       side_gain={11:1,9:-1},symmetric_vs_fp={9:1,1:-1}).items():
        effects[name]={}
        for key in ['ap_all','ap200',*m['fields'][-4:]]:
            delta=sum(100*z[key][:,i].astype(float)*n for i,n in w.items())
            effects[name][key]=bs.ci(bs.total(delta))
    write('interaction.json',effects)
if __name__=='__main__':interaction()
