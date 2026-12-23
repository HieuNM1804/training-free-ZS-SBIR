# Tái lập phép đo tương quan CLS và patch

Nhánh research/cls-patch-sign-origin, commit nền e04f01ef40504c31c564b8cfdf6853175ac83488 cùng [bản kê](sign-sha256.txt). Các bản kê cũ cập nhật tham chiếu README và SHA của những bản kê dẫn tới README. Không đổi số liệu đã khóa.

## Tính lại từ các tệp đã lưu

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_sign
~~~

[Mã kiểm tra](../../../experiments/ext1_visual_error_audit/verify_sign.py) so 40 trung bình của hai nửa nguồn, đồng nhất thức 22 hiệu và giá trị, kiểm tra tệp nguồn rồi dựng lại ba bảng. [Mã tính khoảng](../../../experiments/ext1_visual_error_audit/sign_report.py) dùng lại hàm align của phép đo trước và dựng lại trung bình 50 token tại T để so với kết quả độc lập trong canvas-sketch và canvas-photo.

## Tái lập trên GPU

Khôi phục bản sao đầu vào theo [lần đo trước](reproduce-canvas.md), giữ đủ tệp kế hoạch và mã nguồn. Dùng Kaggle hai T4, batch 64, seed 42.

~~~sh
set -eu
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit.sign
CUDA_VISIBLE_DEVICES=0 python -m "$pkg" sketch "$base" &
p0=$!
CUDA_VISIBLE_DEVICES=1 python -m "$pkg" photo "$base" &
p1=$!
wait "$p0"
wait "$p1"
~~~

Giữ riêng hai cặp NPZ và JSON sign-sketch và sign-photo. [Mã GPU](../../../experiments/ext1_visual_error_audit/sign.py) đối chiếu đầu đọc fixed-prefix và xác minh tách LayerNorm thành chuẩn hóa rồi nhân hệ số và cộng bias. Lấy nhãn và chỉ số nguồn sau mã hóa. So sánh moment giữa các lần chạy với dung sai cho phép do thứ tự cộng 64 bit trên GPU.

[Giao thức](sign-protocol.md) · [Kết quả](sign.md)
