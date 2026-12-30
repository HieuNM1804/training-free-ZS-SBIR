from analyze import *
from cutoff_report import report

def verify():
    for fname,expected in [('tables.zip','df7e61f25783ebef55883812293c57acfb4ccc917193a8369fe4e58228eedcf5'),('interaction.zip','2207090467a76bf6d550da5ad14ad73336c8b36bfe868577f1112d40fa2bb4d8')]:
        assert digest((rec/fname).read_bytes())==expected
    src=r/'src'
    if src.exists():
        for key,expected in json.loads((src/'executed.json').read_text()).items():assert digest((src/key).read_text(encoding='utf8').encode())==expected,key
    z=zipfile.ZipFile(rec/'interaction.zip');q=zipfile.ZipFile(rec/'tables.zip');rows=[]
    for i,n in [(1,14179),(2,12694)]:
        def data(blob,key):return np.load(io.BytesIO(blob.read(f'{i}/{key}.npz')))
        summ=data(q,'summary'); ref=archive(n,i,summ['y']); assert len(summ['y'])==n
        if src.exists():assert json.loads((src/'config.json').read_text())['coverage'][f'sketchy_{i}'][1]==ref['ids']
        new=data(z,'replace');null=data(z,'nulls');met=data(z,'cutoff')
        for key in new:
            v=new[key];m=null[key];assert np.array_equal(v[:,0],m[:,0]) and np.array_equal(v[:,0]-v[:,1],m[:,1])
            a,b,c,d,e=m.sum(0); assert np.isclose(a/(20*n),1-met[key][:,7].mean(dtype=float))
            rows.append(dict(split=i,method=key,turnover=a/(n*20),same_class=b/a,random_expectation=c/a,ranks21_200_expectation=d/a,from_below200=v[:,2].sum()/a,wrong_top1_class_changed=v[:,3].mean(),wrong_top1_id_changed=v[:,4].mean()))
        for key in ['responses','interaction','nulls','cutoff','replace']:
            assert 'done' in z.read(f'{i}/{key}.log').decode().splitlines()[-1]
        print(i,'source',q.read(f'{i}/base.json').decode()[:340],z.read(f'{i}/responses.log').decode().splitlines()[-1])
    table('replacement',rows)
    main();report();print('Verified',len(rows),'negative controls, IDs, arrays, logs and bootstraps')
if __name__=='__main__':verify()
