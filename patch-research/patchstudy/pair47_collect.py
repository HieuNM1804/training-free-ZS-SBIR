from strokegrid_status import R,remote
import hashlib,json,time
for _ in range(15):
    log=remote("from pathlib import Path as _p47\n_r47=_p47('/content/fp80_b32/patchstudy')\nprint((_r47/'pair47.log').read_text()[-2400:]);print((_r47/'pair47stats.log').read_text())",'Pair stats status')
    if 'Traceback' in log:raise ValueError(log[-600:])
    if 'STATS-DONE' in log:break
    time.sleep(10)
else:raise TimeoutError
for line in log.splitlines():
    if not line.startswith('PAIR47STATS '):continue
    _,sha,text=line.split(' ',2);assert hashlib.sha256(text.encode()).hexdigest()==sha
    d=json.loads(text);j={'14179':'1','12694':'2'}[str(d['n'])]
    assert d['rgb']==json.loads((R/f'phmax_summary_{j}.json').read_text())['rgb'] and d['sha256'] in log
    dest=R/f'pair47_{j}.json';s=json.dumps(d,indent=2);assert not dest.exists() or dest.read_text()==s
    dest.write_text(s);print(j,d['nearest']['ap'],d['pair47']['ap'],d['ap_diff'],d['old_auc'],d['new_auc'],d['nearest']['oracle_gate'],d['pair47']['oracle_gate'])
for j in '12':assert (R/f'pair47_{j}.json').is_file()
