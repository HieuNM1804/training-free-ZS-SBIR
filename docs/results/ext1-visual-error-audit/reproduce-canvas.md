# Kiểm tra phép đo trên các vùng có đầu vào giống nhau

Nhánh research/empty-patch-context, commit nền e04f01ef40504c31c564b8cfdf6853175ac83488 và [bản kê](canvas-sha256.txt). Dùng cùng worktree. Khi cập nhật README, chỉ sửa tham chiếu của tài liệu và các bản kê chứa nhau. Không thay nội dung tệp thực nghiệm trước đó.

## Tái lập bằng các bản ghi đã lưu

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_canvas
~~~

[Mã kiểm tra](../../../experiments/ext1_visual_error_audit/verify_canvas.py) so trung bình hai chiều tách nguồn, sự khác biệt ở hai điều kiện và kết luận đã khóa. Phần kiểm tra công thức phương sai liệt kê tất cả tập con cho từng n từ 1 tới 9 và m từ 1 tới n, tổng 45 trường hợp. [Mã phân tích](../../../experiments/ext1_visual_error_audit/canvas_report.py) chạy trên CPU với Python và NumPy. Cần cả tệp depth-flat-sketch và individual-sketch trong results. Hai phép cộng cùng vector theo lớp bằng index_add trên GPU có thể khác thứ tự cộng. Chênh lớn nhất quan sát được 2,22 × 10⁻¹⁵. Dùng sai số tuyệt đối 10⁻¹² ở kiểm tra hai trung bình đáng lẽ trùng nhau. Không thay đổi điều kiện loại hay số liệu.

## Tái chạy trên Kaggle

Dùng bản sao riêng có đủ các tệp mã nguồn và kế hoạch, cache cùng hai tensor broadcast gốc và individual-sketch như trong [hướng dẫn trước](reproduce-gain.md). Dùng hai T4 với seed 42 và batch 64.

~~~sh
set -eu
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit.canvas
CUDA_VISIBLE_DEVICES=0 python -m "$pkg" sketch "$base" &
p0=$!
CUDA_VISIBLE_DEVICES=1 python -m "$pkg" photo "$base" &
p1=$!
wait "$p0"
wait "$p1"
~~~

[Mã GPU](../../../experiments/ext1_visual_error_audit/canvas.py) kiểm tra đầu đọc gốc với vector đã lưu ở tất cả 14.179 sketch và 17.100 photo. Chỉ lấy nhãn sau mã hóa. Giữ riêng hai cặp tệp canvas-sketch và canvas-photo ở thư mục results. Kiểm tra các mảng trung bình và moment trong sai số số học khi dùng lần chạy mới.

[Giao thức](canvas-protocol.md) · [Kết quả](canvas.md)
