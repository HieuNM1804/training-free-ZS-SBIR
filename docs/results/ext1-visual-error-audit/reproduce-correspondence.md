# Tái lập phân tích mức nhầm lẫn theo photo và ứng viên 15

Dùng cùng worktree và commit nền e04f01ef40504c31c564b8cfdf6853175ac83488. Mã thăm dò và kết quả đang nằm trong bản làm việc. Cần giữ các tệp đã ghi trong [bản kê SHA-256 mới](correspondence-sha256.txt) và các bản kê trước. Commit nền chưa chứa kết quả mới.

| Bước | Nhánh | Cặp tệp NPZ và JSON |
|---|---|---|
| Phương sai của đầu đọc | research/frozen-photo-response | response-linear, response-gram |
| Phần tham số cố định và giới hạn thứ tự chung | research/content-free-response | content-free-sketch, content-free-photo |
| Độ tương ứng theo từng chiều | research/patch-correspondence-null | correspondence-base, correspondence-transfer |

## Từ dữ liệu lưu trên máy

Từ gốc worktree, Python và NumPy có thể chạy bộ kiểm tra sau.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_correspondence
~~~

Chương trình tạo lại 12 bảng và so mã băm trước và sau. Duyệt đủ hoán vị của 5 vị trí để kiểm chứng phương sai và 720 thứ tự của 6 hàng để xác nhận cận với dữ liệu giả lập nhỏ. Các phép kiểm trên số giả lập không tham gia đánh giá retrieval. Với dữ liệu thật, mã kiểm tra phép tính trên từng hàng và số liệu nguồn từ lần chạy trước. Bản kê cũ cập nhật SHA-256 của README và candidate_ledger.py khi thêm thí nghiệm 15. Mã các thí nghiệm cũ và toàn bộ bảng 9 đến 14 được giữ nguyên.

## Chạy độc lập trên Kaggle

Dùng một bản sao làm việc riêng với đầy đủ mã và các tệp kế hoạch ở đúng đường dẫn. Khôi phục [cache Ext‑1](restore.md) trên hai T4. Chạy các cặp tiến trình sau theo thứ tự. Bước tính tham chiếu không ảnh cần đúng checkpoint ban đầu.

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
run_pair response linear gram
run_pair content_free sketch photo
run_pair mvp.correspondence sketch photo
run_pair mvp.correspondence_eval transfer base
~~~

Chép sáu cặp kết quả ở results của bản chạy vào bản sao kiểm tra của [thư mục số liệu](results). Không ghi đè bản gốc. Từng JSON ghi hash mã nguồn, kế hoạch, đường dẫn, checkpoint, thiết bị, seed và hash kết quả. Các trường thời gian có thể khác. Mỗi ảnh chỉ cần một lượt trích xuất CLIP. Không tải các cache đặc trưng lớn về ổ D.

Các lệnh CPU riêng dùng cả kết quả trước của [phân tích nguồn](reproduce-direction.md) và [phân bổ lỗi](reproduce-angular.md).

~~~powershell
python -m experiments.ext1_visual_error_audit.response_report
python -m experiments.ext1_visual_error_audit.content_free_report
python -m experiments.ext1_visual_error_audit.order_bound
python -m experiments.ext1_visual_error_audit.correspondence_report
python -m experiments.ext1_visual_error_audit.candidate_ledger
~~~

Chỉ dùng dữ liệu Ext‑1. Thống kê nhiều photo, chỉ số lớp và chia nguồn chỉ phục vụ phân tích sau khi đã có thứ hạng. Các mốc khác chỉ đọc số liệu đối chiếu sau khi chấm.

[Chẩn đoán](photo-response.md) · [Ứng viên 15](correspondence-results.md) · [Trình kiểm chứng](../../../experiments/ext1_visual_error_audit/verify_correspondence.py)
