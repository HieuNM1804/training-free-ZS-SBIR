# Kiểm tra năng lượng và các lần đảo hạng

Nhánh research/affine-invariant-write, commit nền e04f01ef40504c31c564b8cfdf6853175ac83488 và [bản kê mã cùng kết quả](gain-sha256.txt). Thí nghiệm chỉ dùng các vector đã chốt trên Sketchy Ext‑1. Không thay thuật toán truy hồi. Khi cập nhật README chỉ đổi tham chiếu checksum của tài liệu và các bản kê dẫn tới nó.

## Chạy lại phân tích từ kết quả từng truy vấn

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_gain
~~~

Kiểm tra ở gốc worktree bằng Python và NumPy. [Chương trình](../../../experiments/ext1_visual_error_audit/verify_gain.py) đọc kết quả thô, đối chiếu AP của mọi truy vấn, kiểm tra thứ tự ảnh, điểm cosine với ảnh nguồn, tổng chi phí, 100 phép bỏ một lớp khỏi tổng và tính lại năm bảng. Số liệu năng lượng cùng lớp được kiểm tra cả với ma trận lặp lại đã đo trước. Dùng [phân tích năng lượng](../../../experiments/ext1_visual_error_audit/gain_report.py) và [phân tích đảo hạng](../../../experiments/ext1_visual_error_audit/flips_report.py).

## Chạy lại trên hai T4

Chuẩn bị bản sao riêng với mã, checkpoint, cache và các kết quả của [phép tách U, G, R](reproduce-broadcast.md) cùng [phép chiếu](reproduce-affine.md). Cần các tensor broadcast của cả hai miền, broadcast-bias và affine của sketch, JSON tương ứng và cặp tệp individual-sketch trong results. Mã chạy từ gốc worktree, seed 42.

~~~sh
set -eu
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit
run_pair() {
    CUDA_VISIBLE_DEVICES=0 python -m "$pkg.$1" uniform "$base" &
    p0=$!
    CUDA_VISIBLE_DEVICES=1 python -m "$pkg.$1" original "$base" &
    p1=$!
    wait "$p0"
    wait "$p1"
}
run_pair gain
run_pair flips
~~~

So sánh bốn cặp NPZ và JSON gain-uniform, gain-original, reversals-uniform, reversals-original. [Phép đo trên hai nửa nguồn](../../../experiments/ext1_visual_error_audit/gain.py) tính trực tiếp tích chéo của hai chênh lệch và kiểm tra cách tính bằng hiệu hai trung bình. [Bộ đếm Triton](../../../experiments/ext1_visual_error_audit/flips.py) lưu hạng và nhóm hòa điểm ở hai phần 16 bit của cùng số nguyên. Tính bằng hai kích thước khối 16 × 64 và 8 × 128 trên cùng dữ liệu, yêu cầu kết quả giống hệt ở từng phần tử trước khi cộng theo lớp. Kiểm tra thêm bằng cách đếm trực tiếp trên dữ liệu giả lập có điểm hòa và trên một truy vấn thật ở mỗi lớp có chỉ số 0, 12, 24 của từng phép so sánh.

Khi xếp hạng giữ nguyên thứ tự 17.100 hàng. Chỉ sau khi có hạng mới đặt các hàng chung lớp cạnh nhau để tính nhanh theo khối. Cả hạng lớn nhất và số nhóm hòa đều không vượt quá 17.100, nên từng số vừa trong 16 bit. Mọi chỉ số trùng được giữ kể cả khi pixel giống hệt.

[Phân tích](gain.md) · [Giao thức năng lượng](gain-protocol.md) · [Giao thức đảo hạng](flips-protocol.md)
