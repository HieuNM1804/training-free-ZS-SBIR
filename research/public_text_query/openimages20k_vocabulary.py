"""A benchmark-independent expansion of 601 Open Images names to exactly 20,000."""
from pathlib import Path
import csv,hashlib,io,json,unicodedata
P=Path('/kaggle/working/clip-rank')
SOURCE='https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv'
CATALOG_SHA='84a4373a0efb7fd6d93fe19b0e7ceb6c1b855c233d13b9b78a9a33655c9fdce3'
BASE_SHA='040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3'

def build(output):
    raw=(P/'public-glossary/oidv7-class-descriptions.csv').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==CATALOG_SHA
    base_raw=(P/'words.json').read_bytes()
    assert hashlib.sha256(base_raw).hexdigest()==BASE_SHA
    base=json.loads(base_raw);assert len(base)==len(set(base))==601
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8'))))
    assert all(len(row)==2 for row in rows)
    def normalize(name):return ' '.join(unicodedata.normalize('NFKC',name).casefold().split())
    names={normalize(row[1]) for row in rows}
    assert set(base)<=names
    candidates={name for name in names if name and name.isascii()}-set(base)
    def order(name):return hashlib.sha256(('openimages20k-v1\0'+name).encode()).hexdigest(),name
    added=sorted(candidates,key=order)[:20000-len(base)]
    words=base+added;assert len(words)==len(set(words))==20000
    assert words[:601]==base and all(word.isascii() for word in words)
    output=Path(output);output.mkdir(exist_ok=True)
    path=output/'words.json';path.write_text(json.dumps(words,ensure_ascii=True,indent=2))
    report=dict(source=SOURCE,catalog_sha256=CATALOG_SHA,catalog_rows=len(rows),
        catalog_unique_names=len(names),non_ascii_names_excluded=sum(not s.isascii() for s in names),
        ascii_candidate_count=len(candidates),base_size=601,added_size=len(added),size=len(words),
        vocabulary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        selection='preserve original 601; ASCII names sorted by SHA256(openimages20k-v1 + NUL + name); take 19399',
        normalization='Unicode NFKC, casefold, collapse whitespace',wordnet_used=False,
        benchmark_labels_used=False,images_used=False,performance_selection=False)
    (output/'vocabulary-provenance.json').write_text(json.dumps(report,indent=2))
    return words,report
