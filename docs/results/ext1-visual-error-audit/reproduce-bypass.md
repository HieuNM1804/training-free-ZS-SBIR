# Tái lập các đối chiếu từng ảnh và thử nghiệm 16

Mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Chẩn đoán ở nhánh research/individual-order-transfer. Ứng viên thứ 16 ở research/penultimate-attention-bypass. Các mã và tệp thăm dò vẫn ở cùng worktree, chưa commit. Đối chiếu theo [bản kê mới](bypass-sha256.txt) cùng các bản kê trước. SHA-256 của README và candidate_ledger.py được cập nhật khi thêm lượt thứ 16. Tệp thực nghiệm cũ và bảng 9 đến 15 được giữ nguyên.

## Kiểm chứng trên CPU

Từ gốc worktree, dùng Python và NumPy.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_bypass
~~~

Kiểm tra tám bản ghi NPZ/JSON mới, tách nguồn, chỉ mục, mã nguồn, các điểm đầu mút và phép phân rã tuyến tính. Tạo lại 12 bảng, yêu cầu mã băm trước và sau trùng nhau. Kiểm chứng này dùng số liệu đã ghi. Nó không thay thế việc trích xuất lại CLIP.

## Chạy trên hai T4

Tạo bản sao làm việc riêng gồm mã của worktree và tệp giao thức. [Khôi phục cache Ext‑1](restore.md) và [tạo lại quỹ đạo theo tầng](trajectory.md) cho cả hai miền nếu chưa có. Dùng đúng dữ liệu và checkpoint đã khóa. Đặt cặp tệp burden-cost và response-linear từ [thư mục kết quả](results) vào thư mục results phía Kaggle. Hai tệp này chỉ cung cấp dữ liệu sau xếp hạng cho phân tích thứ tự và ghép cặp. Không dùng trong mvp.bypass. Mỗi lệnh sau gọi hai tiến trình. Chạy theo thứ tự để lưu dữ liệu cho bước sau.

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
run_pair individual sketch source
run_pair reversal sketch source
run_pair preference_path sketch photo
run_pair mvp.bypass sketch photo
run_pair mvp.bypass_eval transfer base
~~~

Chép các cặp NPZ và JSON sau vào bản sao kiểm chứng ở máy local, giữ bản gốc để đối chiếu. Các tệp gồm individual-sketch, individual-source, reversal-sketch, reversal-source, preference-path-sketch, preference-path-photo, bypass-transfer, bypass-base. Dữ liệu đầy đủ cần có các tệp cũ transition-natural, zero, recorded và mốc B1 cùng đúng đường dẫn. Mỗi bản kê JSON lưu hash nguồn, hash đầu vào, thiết bị, seed và nhánh. Các bước phân tích riêng trên CPU là

~~~powershell
python -m experiments.ext1_visual_error_audit.individual_report
python -m experiments.ext1_visual_error_audit.reversal_report
python -m experiments.ext1_visual_error_audit.preference_path_report
python -m experiments.ext1_visual_error_audit.bypass_report
python -m experiments.ext1_visual_error_audit.bypass_domains
python -m experiments.ext1_visual_error_audit.candidate_ledger
~~~

[Đối chiếu từng ảnh](individual.md) · [Ứng viên giữ MLP](bypass-results.md) · [Kiểm chứng](../../../experiments/ext1_visual_error_audit/verify_bypass.py) · [Giao thức trước](reproduce-correspondence.md)
