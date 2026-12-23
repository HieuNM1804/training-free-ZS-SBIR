# Tái lập từ đầu vào residual đến lỗi của bộ nhớ

**Hai nhánh trong cùng worktree.** Nhánh research/uniform-write-origins dùng cho phần phân rã và đối chứng từng nguồn. Nhánh research/writer-association dùng cho ứng viên bộ nhớ và phân tích lỗi của nó. Mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Mã thăm dò và số liệu lưu trong bản làm việc, chưa commit. Thư mục D hiện chỉ lưu thống kê cần thiết, không lưu các bảng token mới hay ma trận 14.179 × 17.100.

## Kiểm chứng cục bộ

Từ gốc worktree, Python và NumPy có thể đọc các tệp kết quả Ext‑1 đã lưu để tái tạo các bảng mới, kiểm tra mốc gốc, các phép phân rã, cận AP và quyết định loại.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_origins
~~~

Lệnh này tái tạo các bảng CSV rồi kiểm tra lại mã băm. Để chỉ đọc, có thể chạy `python -m experiments.ext1_visual_error_audit.verify` và kiểm tra [danh sách SHA-256 mới](origins-sha256.txt). Mã băm của README trong bản kê đợt đầu và candidate_ledger.py trong bản kê đợt hai được cập nhật sau khi bổ sung thí nghiệm thứ 11. Không thay các tệp kết quả hoặc mã trích xuất đã được đóng băng của đợt trước.

## Tái tạo trên Kaggle

Dùng cùng môi trường Kaggle với hai T4 và NumPy, threadpoolctl. Khôi phục [đầu vào](restore.md) và thực hiện [bước readout_parts của lần trước](reproduce-readout.md) cho cả hai miền. Dùng một bản sao riêng của thư mục chạy để bảo toàn các tệp lưu. Tải lên đầy đủ các mã, kế hoạch và tệp cần thiết theo đúng cấu trúc, gồm cả disjoint.py, readout_parts.py và các phụ thuộc của evaluator. Các script dừng nếu mã băm của cache đầu vào, checkpoint hay thứ tự đường dẫn không khớp.

~~~sh
set -eu
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit
run_pair() {
    CUDA_VISIBLE_DEVICES=0 python -m "$pkg.$1" "$2" "$base" &
    p0=$!
    CUDA_VISIBLE_DEVICES=1 python -m "$pkg.$1" "$3" "$base" &
    p1=$!
    wait "$p0"
    wait "$p1"
}
run_pair origins sketch photo
CUDA_VISIBLE_DEVICES=0 python -m "$pkg.origin_scores" "$base"
CUDA_VISIBLE_DEVICES=1 python -m "$pkg.chord" "$base"
run_pair mvp.writer sketch photo
run_pair mvp.writer_eval transfer base
run_pair ties writer fixed
run_pair selection writer rotated
CUDA_VISIBLE_DEVICES=1 python -m "$pkg.loss_change" "$base"
~~~

Sao chép chín cặp JSON và NPZ từ thư mục results trên Kaggle về bản sao kiểm tra của [thư mục số liệu](results). Các bản kê JSON chứa hash của từng script, kế hoạch, đầu vào và đầu ra cụ thể. Với phiên chạy mới, so sánh ID, AP và thống kê theo truy vấn, vì metadata hoặc tệp nén có thể khác byte. Lệnh verify_origins trên bản lưu cũ còn kiểm tra hash byte riêng của bản lưu.

| Phép đo | Mã tạo dữ liệu | Kiểm chứng sau chấm | Tên tệp kết quả |
|---|---|---|---|
| Đường U | [trích](../../../experiments/ext1_visual_error_audit/origins.py), [tổng hợp](../../../experiments/ext1_visual_error_audit/origin_scores.py) | [nhóm và khoảng tin cậy](../../../experiments/ext1_visual_error_audit/origins_report.py) | origins |
| Đổi hướng theo nguồn | [tách thành phần](../../../experiments/ext1_visual_error_audit/chord.py) | [đối chiếu](../../../experiments/ext1_visual_error_audit/chord_report.py) | chord |
| Bộ nhớ | [mã hóa](../../../experiments/ext1_visual_error_audit/mvp/writer.py), [xếp hạng](../../../experiments/ext1_visual_error_audit/mvp/writer_eval.py) | [ngưỡng](../../../experiments/ext1_visual_error_audit/writer_report.py) | writer-base, writer-transfer |
| Hòa điểm | [cận thứ hạng](../../../experiments/ext1_visual_error_audit/ties.py) | [liệt kê trường hợp nhỏ](../../../experiments/ext1_visual_error_audit/tie_report.py) | ties-fixed, ties-writer |
| Chọn neuron | [mục có xác suất cao nhất](../../../experiments/ext1_visual_error_audit/selection.py) | [phân bố và đối chiếu](../../../experiments/ext1_visual_error_audit/selection_report.py) | selection-writer, selection-rotated |
| Chi phí AP | [chi phí cặp và hạng](../../../experiments/ext1_visual_error_audit/loss_change.py) | [chi phí](../../../experiments/ext1_visual_error_audit/loss_report.py), [tần suất](../../../experiments/ext1_visual_error_audit/exposure_report.py) | loss-change |

Biểu diễn và chấm điểm giữ nguyên tất cả ảnh trùng. Các mã sử dụng nhóm nguồn, nhãn lớp, lựa chọn của ảnh bên kia hoặc phân bố toàn tập chỉ dùng cho thống kê sau khi chấm. Kết quả trên Ext‑1 chưa chứng minh khả năng chuyển tập.
