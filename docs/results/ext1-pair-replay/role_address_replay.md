# Tái lập loạt thử nghiệm địa chỉ patch

19/12/2026 · Chỉ Sketchy Ext‑1 phát triển. Nền Git `4922e2062bfe5a10ca2e4fd114e44c05987736e5`. Mã thăm dò được lưu trong worktree kèm SHA‑256 tại thời điểm chạy. Mốc Git chỉ xác định phiên bản nền. Không cần truy cập TU hay Ext‑2. Giữ nguyên mọi ảnh và dùng một CLIP ViT‑B/32.

## Kiểm tra CPU

Từ thư mục gốc của worktree với Python, NumPy và PyTorch đã cài, chạy `python -X utf8 -m experiments.ext1_pair_replay.verify_address`. Bộ kiểm tra đọc bản sao tạm của dữ liệu đã lưu để tính lại báo cáo, kiểm tra tham chiếu, số lớp, số ảnh, các giá trị đối chứng và thử tensor giả. Điểm z đã chuyển tập có lệnh kiểm tra riêng `python -X utf8 experiments/z_transfer/report.py`. Kiểm tra CPU không chạy lại ViT.

## Tái tạo từ ảnh gốc trên Kaggle

Cần dữ liệu Sketchy và checkpoint được gắn tại đường dẫn như trong [stage_ext1](../../../experiments/ext1_visual_error_audit/stage_ext1.py) và [capture](../../../experiments/ext1_visual_error_audit/capture.py). Đặt mã tại `/kaggle/working/ext1-visual-error-audit`, vào thư mục đó và dùng thư mục kết quả mới. Cung cấp `docs/results/ext1-visual-error-audit/results/zero.json` dưới tên `results/zero.json` cho bước kiểm tra danh sách, giữ nguyên các tệp token và ID đi kèm mã. Các lệnh dưới đây được chạy ở chế độ dự đoán, mỗi tiến trình một GPU T4. Bước dựng lại cache sau khi đổi phiên cho giá trị kiểm tra trùng từ bit đầu đến cuối.

```python
import subprocess, sys

def call(statement):
    subprocess.run([sys.executable, "-u", "-c", statement], check=True)

call("from experiments.ext1_visual_error_audit.stage_ext1 import stage; stage()")
for role in ["sketch", "photo"]:
    call("from experiments.ext1_visual_error_audit import capture as io; "
         "from experiments.ext1_visual_error_audit.mvp import freeze; "
         f"io.run({role!r}); freeze.freeze({role!r})")

for mod in [
    "native_support", "role_headproduct", "role_jointhead", "role_jointrank",
    "role_jointgeometry", "role_latentcls", "role_addressproof",
    "role_reindex", "role_reindexshell", "role_addresspair",
    "role_addressclass", "role_addressclass43",
    "role_crossindex", "role_crossindex43",
    "role_writebind", "role_writebind_paths", "role_writeoff",
    "role_bindingdepth", "role_inputradius", "role_entrysignal", "role_readspread",
    "role_energyclamp", "role_energyclamp_z", "role_displace", "role_displace_ind",
    "role_pairvariance", "role_pairvariance_dev", "role_domainswap", "role_domainswap_fixed",
    "role_rivalshift", "role_rivalshift_fixed", "role_rivalorder",
    "role_rivalorder_fixed", "role_rivalorder_cls", "role_rivalorder_z", "role_return",
    "role_contrast", "role_contrast_photo",
    "role_semanticcross", "role_semanticcross_f", "role_span", "role_span_photo",
    "role_unitspan", "role_unitspan_photo", "role_moments", "role_moments_random",
    "role_crossmass", "role_crossmass_random", "role_b1inverse", "role_b1inverse_ctrl",
    "role_b1channel", "role_b1channel_w", "role_b1spectrum", "role_b1spectrum_w",
    "role_b1shape", "role_b1shape_w", "role_b1interfere_resume", "role_b1interfere_ctrl",
    "role_b1atoms", "role_b1access", "role_b1paired", "role_b1paired_fix",
    "role_b1trace", "role_b1trace_photo", "role_b1trace_audit",
    "role_b1penult", "role_b1penult_w",
    "role_b1auc",
    "role_b1risk", "role_b1risk_w",
    "role_b1duel", "role_b1duel_w",
    "role_b1witness", "role_b1witness_w",
    "role_b1swap", "role_b1swap_ctrl",
    "role_b1ledger", "role_b1ledger_ctrl",
    "role_b1ledger_b", "role_b1ledger_b_ctrl",
    "role_b1strong", "role_b1strong_w",
    "role_b1fold", "role_b1fold_44",
]:
    subprocess.run([sys.executable, "-u", "-m", "experiments.ext1_pair_replay." + mod],
                   check=True)
```

Các lệnh tính kết quả trong `results/`. Không ghi đè các đầu ra đã lưu khi kiểm chứng. Đối chiếu các file NPZ mới với bản gốc và dùng các module đuôi `_report` ở thư mục báo cáo. Hai điều kiện của reindex dùng chung một báo cáo. Phép kiểm tra độ nhạy theo lớp chỉ đọc tổng đã lưu. Mã băm có thể thay đổi do phiên bản tuần tự hóa, do đó cũng cần đối chiếu riêng các trường dữ liệu nếu phát sinh khác biệt. Đối chứng R lấy từ lần chạy đã kiểm tra trên mỗi lớp trong [phân tích hình học](role_jointgeometry.md).

Tiếp theo trên cùng nền Git, đối chứng đổi chéo thuộc nhánh `research/shared-competition-readout`, các phép tách năng lượng thuộc `research/spatial-write-coupling` và ứng viên theo cặp thuộc `research/attention-displacement`. Các thư mục làm việc chứa mã nguồn được đối chiếu bằng SHA‑256. Khi chạy lại từ đầu, các báo cáo CPU cũng dùng các mốc đã lưu trong `radial.npz`, `role_visualdepth.npz`, `role_metricshift.npz`, `role_rgb_api.npz`, `content_measure.npz`, `role_carrier.npz` và `refine_measure.npz`. File `role_bindingdepth.npz` do GPU tạo có trung bình trên các head và trên các lớp, không chứa ảnh. Chạy các module đuôi `_report` tương ứng sau khi đối chiếu với thư mục báo cáo. Dùng các báo cáo ở `role_writebind`, `role_energyclamp` và `role_displace` cho cả hai tiến trình mỗi nhóm.

Ngày 22/12, hai lượt tách moment thuộc `research/attention-displacement`. Bốn quan hệ giữa hai miền thuộc `research/matched-domain-contrast`. Cả hai cùng nền Git nêu trên. Báo cáo tương ứng là `role_pairvariance_report`, `role_signaltransfer_report` và `role_domainswap_report`. Phân tích độ khó chung giữa cách đọc dùng thêm `support_split.npz` và `native_support.npz`. Sau khi có các bảng kết quả, từ gốc worktree có thể dựng lại [biểu đồ tương tác](role_depthplot.html) bằng `python -X utf8 -m experiments.ext1_pair_replay.role_depthplot`.

Ngày 22/12, phân bổ lỗi và đảo thứ tự dùng nhánh `research/matched-rival-shift` trên cùng nền. Các báo cáo CPU là `role_rivalshift_report`, `role_rivalorder_report` và `role_rivalbias_report`. Mô-đun cuối chỉ dùng các tổng sau chấm. Phép kiểm tra CLS ở hai block liên tiếp dùng `research/cls-immediate-return`. Đọc kết quả bằng `role_return_report`. Cả `native18.pt` và `native_support.npz` được tái tạo và đối chiếu SHA‑256 với bản ngày 18/12.

Phép phân rã hai tác dụng của CLS có mã trên `research/cls-conditional-contrast` cùng nền. Từ hai tệp kết quả, chạy `python -X utf8 -m experiments.ext1_pair_replay.role_contrast_report`. Tái tạo [biểu đồ các lớp gây nhầm](role_rivalplot.html) bằng `python -X utf8 -m experiments.ext1_pair_replay.role_rivalplot`. Nhãn trên biểu đồ lấy từ `zero.json` sau khi hoàn thành suy luận. Biểu đồ không gửi dữ liệu ra ngoài.

Ngày 22/12, các phép đo đổi chéo văn bản dùng `research/semantic-role-contrast`, phép chiếu tự do và có ràng buộc cùng thuộc `research/role-span-limit`. MVP hai vai trò và phân bổ mất AP dùng `research/dual-role-moments`. Bộ giải mã và đối chứng của B1 lần lượt dùng `research/b1-inverse-role` và `research/b1-name-channel`. Mỗi cặp module GPU dùng chung báo cáo CPU theo tên module đầu và hậu tố `_report`. B1 chỉ sử dụng trường W của cache văn bản 601 tên. Các trường từ mở rộng không tham gia vào thuật toán B1.

## Ranh giới suy luận

Trên `research/b1-independent-vocabulary-audit`, giữ `role_b1coverage.json` để tổng hợp sau chấm. Có thể tạo lại bằng `python -m experiments.ext1_pair_replay.b1_names_after` từ mã tokenizer cục bộ của đợt ngày 18/12. Cần hai kết quả cũ `role_conditioned.npz` và `refine_pivotal.npz` làm tham chiếu cho `role_b1coverage_report`. Hai lượt GPU với seed 43 và 44 dùng chung `role_b1fold_report`. Mã GPU không nạp bảng tên lớp.

Hai lượt `role_b1strong` và `role_b1strong_w` chỉ chấm lại mốc cũ. Sau khi lưu, dùng `role_b1strong_report`, dựng lại biểu đồ rồi chạy `python -X utf8 -m experiments.ext1_pair_replay.b1_snapshot` để kiểm tra gói phân tích CPU của vòng B1 trong thư mục tạm. Lệnh tạo tệp zip dưới `artifacts/b1-analysis` với tên xác định bởi mã kiểm tra. Gói không chứa ảnh hay checkpoint.

Trên `research/b1-fixed-risk-transfer`, dùng `role_b1ledger_report` và `role_b1ledger_b_report` với các bảng tên cố định theo W₀ rồi B1. Từ gốc worktree chạy `python -X utf8 -m experiments.ext1_pair_replay.role_b1plot` để dựng [biểu đồ tương tác](role_b1plot.html) từ các tổng đã kiểm tra. Không cần mạng khi xem.

Các lượt đo trên 512 mẫu đảo hạng mỗi truy vấn cần giữ hai file từ `role_b1risk` và các đầu ra `role_b1duel` trước khi chạy `role_b1witness`. Cùng nhánh `research/b1-risk-weighted-witness`. Chạy báo cáo CPU `role_b1duel_report` và `role_b1witness_report`. Trên `research/b1-swap-information`, dùng `role_b1swap_report` sau khi có cả hai tệp kết quả. Kiểm tra trực tiếp công thức bằng `check_role_swap`.

Sau khi chấm hai lượt can thiệp MLP, `role_b1signalbound_report` chỉ đọc các AP đã lưu. Trên `research/b1-paired-utility`, `role_b1auc` cần cache CLS của hai lượt trace. Trên `research/b1-risk-weighted-witness`, chạy cả hai lượt `role_b1risk` rồi đọc `role_b1risk_report`. Kiểm tra đối chiếu bằng `check_role_auc` và `check_role_risk`. Các phép đo tách nửa, AUC và phí AP chỉ chẩn đoán sau chấm.

Trên `research/b1-name-trajectories`, chạy hai lượt trace trước `role_b1trace_audit`. Giữ lại `trace601_q.pt` và `trace601_g.pt` trong thư mục tạm của notebook để kiểm tra kích thước lô. Báo cáo `role_b1trace_report` cần các tệp NPZ của cả ba lượt. Trên `research/b1-penultimate-write`, chạy hai lượt `role_b1penult` và `role_b1penult_w` rồi `role_b1penult_report`. Các thủ tục này dùng cùng nền Git.

Phân tích thứ hạng tên `role_b1access_report` cần đầu ra của `role_b1atoms`, `role_b1shape` và `role_b1interfere_ctrl`. Phép đối chiếu hai nửa nguồn của `research/b1-paired-name-access` có báo cáo `role_b1paired_report` và kiểm thử trên dữ liệu giả `check_role_paired`. Các phân tích này chỉ dùng nhãn sau khi đã có đặc trưng độc lập từng ảnh.

Phép tách dãy và độ dài vẫn dùng `research/b1-name-channel`. Phép thử nhiễu phụ thuộc ảnh trên `research/b1-role-interference` sử dụng `role_b1interfere_resume` để tách kiểm tra độ chính xác số khỏi chấm chính. Cần giữ `role_b1interfere.py` để nạp công thức. Chạy `role_b1interfere_report` cho cả hai lượt. Phép tách AP theo từng tên trên `research/b1-single-name-explanation` dùng `role_b1atoms_report` sau hai lượt `role_b1spectrum`. Cùng nền Git và dữ liệu.

- Đầu vào ảnh RGB, resize bilinear và chuẩn hóa theo pipeline cố định. Không tạo thêm ảnh hoặc gộp dự đoán nhiều phiên bản. Sắp lại chỉ số head chỉ là can thiệp chẩn đoán trong tensor.
- Mỗi mô tả chỉ dùng một ảnh, checkpoint và tài nguyên từ khóa sẵn của z khi đánh giá nhánh tên. Không có thống kê từ gallery để tạo đặc trưng. Mọi lần chấm mAP dùng đủ 17.100 photo. Phép kiểm tra ghép cặp mã hóa đủ rồi chỉ đo phân biệt giữa 2.500 nguồn có sketch, không tính lại mAP.
- Cặp nguồn, nhóm lớp và các bản vẽ khác chỉ dùng để đo sau trích xuất. Chỉ số thắng nguồn là trung bình so với 99 nguồn khác cùng lớp, cân đều nguồn rồi đến bản vẽ. mAP dùng từng truy vấn theo evaluator KD-SBIR. Không đồng nhất mAP@200 với phần 200 hạng đầu của mAP@all.
