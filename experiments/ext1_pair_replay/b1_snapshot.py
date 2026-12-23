"""Package the B1 slice for repeatable CPU-only analysis of saved AP, never data ingestion."""
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import os
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
PKG = Path('experiments/ext1_pair_replay')
OUT = Path('docs/results/ext1-pair-replay')
ENTRY = """# Tái lập các bảng B1 trên Sketchy Ext‑1

Giải nén gói vào một thư mục riêng, chạy `python -X utf8 replay_b1.py`. Môi trường đã đối chiếu dùng Python 3.12 và NumPy. Biểu đồ mở trực tiếp ở `docs/results/ext1-pair-replay/role_b1plot.html`. Bắt đầu với `role_b1ledger.md` để xem cách tách mAP mất. Các lựa chọn oracle được tính sau chấm chỉ phục vụ phân tích.

Gói chứa mã nghiên cứu, các bảng từng truy vấn hoặc từng lớp đã tải từ T4 và mã kiểm tra. Chỉ phát lại các phân tích CPU của vòng B1. Không chứa ảnh, checkpoint, toàn bộ phụ thuộc GPU hoặc kết quả chuyển tập. Những đường dẫn tham chiếu sang nghiên cứu trước trong Markdown cần worktree gốc có nền Git 4922e206. Chi tiết chạy từ ảnh gốc nằm trong role_address_replay.md của worktree. Các nhánh thăm dò chưa được commit.
"""
REPLAY = """from pathlib import Path
from hashlib import sha256
import json,os,subprocess,sys
root = Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='42')
manifest = json.loads((root/'checksums.json').read_bytes())
for name,digest in manifest.items():
    assert sha256((root/name).read_bytes()).hexdigest()==digest,name
outputs = sorted((root/'docs/results/ext1-pair-replay').glob('role_b1*.txt'))
assert len(outputs)==21
for path in outputs:
    out = subprocess.check_output([sys.executable,'-X','utf8','-m','experiments.ext1_pair_replay.'+path.stem+'_report'],text=True,encoding='utf8')
    assert path.read_text(encoding='utf8').strip()==out.strip(),path
    print(path.stem,'OK')
from experiments.ext1_pair_replay.role_b1plot import render
assert render().encode('utf8')==(outputs[0].parent/'role_b1plot.html').read_bytes()
print(len(manifest),'hashes, 21 reports and chart verified')
"""


def collect():
    paths = set()
    for parent in (PKG,OUT):
        for f in (ROOT/parent).glob('role_b1*'):
            if f.suffix in {'.npz','.md','.html','.txt','.py','.json'}:
                paths.add(f.relative_to(ROOT))
    for k in ('native_support','role_metricshift','role_conditioned','refine_pivotal'):
        paths.add(OUT/(k+'.npz'))
    for k in ('native_ties','role_readspread_report','role_contrast_report','role_unitspan',
              'paired_rivals','role_energyclamp','role_writebind','role_bindingdepth','role_rivalshift',
              'refine_measure','check_role_swap','check_role_inverse','check_role_interfere',
              'check_role_auc','check_role_witness','check_role_risk','check_role_duel',
              'check_role_paired','check_role_penult','role_conditioned','refine_pivotal','b1_names_after'):
        paths.add(PKG/(k+'.py'))
    paths.add(Path('baselines/text601_k8_sum/words.json'))
    paths.add(PKG/'native_ids.npy')
    paths.add(Path('docs/results/ext1-visual-error-audit/results/zero.json'))
    data = {f.as_posix():(ROOT/f).read_bytes() for f in sorted(paths)}
    data.update({'README.md':ENTRY.encode(),'replay_b1.py':REPLAY.encode()})
    data['checksums.json'] = json.dumps({k:sha256(v).hexdigest() for k,v in data.items()},
                                        sort_keys=True,indent=2).encode()
    return data


def build(dest):
    data = collect()
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        archive = base/'b1.zip'
        with ZipFile(archive,'w') as stream:
            for name,v in sorted(data.items()):
                stream.writestr(ZipInfo(name,(2026,12,22,0,0,0)),v,compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as stream:
            assert set(stream.namelist())==set(data)
            stream.extractall(base)
        subprocess.run([sys.executable,'-X','utf8','replay_b1.py'],cwd=base,check=True)
        digest = sha256(archive.read_bytes()).hexdigest()
        dest.mkdir(exist_ok=True,parents=True)
        output = dest/('b1-ext1-20261222-'+digest[:12]+'.zip')
        if not output.exists():
            output.write_bytes(archive.read_bytes())
        assert sha256(output.read_bytes()).hexdigest()==digest
        print(output,output.stat().st_size,digest)


if __name__=='__main__':
    build(ROOT/'artifacts'/'b1-analysis')
