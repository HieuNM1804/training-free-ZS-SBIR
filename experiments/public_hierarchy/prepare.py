"""Build a public DAG diagnostic without images or benchmark class names."""
from pathlib import Path
import collections,csv,hashlib,io,json
R=Path('research/clip_training_free_review/openimages_hierarchy');B=Path('baselines/text601_k8_sum')
V=Path('research/public_vocabulary/open-images-v7-classes.csv');words=json.loads((B/'words.json').read_text())
names=dict(csv.reader(io.StringIO(V.read_text(encoding='utf-8'))));lookup={w.lower():i for i,w in enumerate(words)}
h=json.loads((R/'hierarchy.json').read_text());root=h['LabelName'];nodes=set();edges=set();excluded_parts=set()
def visit(x,parent=None):
 key=x['LabelName'];nodes.add(key)
 if parent:edges.add((parent,key))
 for child in x.get('Subcategory',[]):visit(child,key)
 for child in x.get('Part',[]):excluded_parts.add((key,child['LabelName']))
visit(h)
assert len(nodes)==602 and len(words)==601
mapping={n:lookup[names[n].lower()] for n in nodes if n!=root}
assert len(mapping)==601 and set(mapping.values())==set(range(601))
children=collections.defaultdict(set)
for a,b in edges:children[a].add(b)
def descendants(n,stack=()):
 assert n not in stack
 result={n}
 for child in children[n]:result|=descendants(child,stack+(n,))
 return result
roots=sorted(children[root],key=lambda n:mapping[n]);root_ids=[mapping[n] for n in roots]
groups=[sorted(mapping[n] for n in descendants(r)) for r in roots]
assert set().union(*(set(g) for g in groups))==set(range(601))
degree=collections.Counter(i for g in groups for i in g)
payload=dict(words=words,root_ids=root_ids,root_words=[words[i] for i in root_ids],groups=groups,
 edges=sorted([mapping[a],mapping[b]] for a,b in edges if a!=root),
 construction='Subcategory transitive closure, including each root itself. Retain all memberships in the public DAG; no arbitrary single-parent collapse. Part edges excluded.',
 sizes=[len(g) for g in groups],membership_counts=[degree[i] for i in range(601)],
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'hierarchy.json',V,B/'words.json']},
 metadata=dict(node_count=602,unique_subcategory_edges=len(edges),excluded_part_edges=len(excluded_parts),root_count=len(roots),multi_root_words=sum(v>1 for v in degree.values())))
p=Path('experiments/public_hierarchy/structure.json');p.write_bytes((json.dumps(payload,indent=2)+'\n').encode())
print('PUBLIC_STRUCTURE',payload['metadata'],'SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
