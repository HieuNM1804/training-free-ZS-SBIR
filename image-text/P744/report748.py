from audit import *
rows=[['gpu','incorrect','incorrect_source','below_all','above_all','ties','above_available','max_stat_diff']]
for k,h in enumerate(['c59c965b848663249726fb3fcc025a40e9d74b020beee07d47dde0dfd438a6b1','905579029e894c785eff159ae80a9b9b9c1847ef9198cefbab647ff27303ebd8']):
 p=A/f'p748{k}.npz';assert sha(p)==h;z=np.load(p);u=np.load(A/f'p747{k}.npz');assert all(np.array_equal(z[a],u[a])for a in ['ids','hashes','n','v','gap']);assert not z['audit'][:3].any();rows.append([k,*z['audit'],abs(z['v']-u['v']).max()])
table(A/'checks748.csv',rows);print(rows)
