# Tái lập phép đo cùng cosine và phép thử thứ 13

Nhánh research/score-matched-patch-support dùng để đo hỗ trợ theo patch và phân bố theo nét. Nhánh research/sketch-bilinear-evidence dùng để thử giả thuyết và kiểm tra cận AP. Cả hai dùng mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Các thay đổi thăm dò được giữ trong cùng worktree. Commit nền riêng lẻ chưa chứa mã thử nghiệm. [Danh sách mã băm](bilinear-sha256.txt) bao gồm mã, kế hoạch, kết quả, tài liệu và liên kết đến bản kê cũ.

## Tái lập từ bản ghi Ext‑1 cục bộ

Chạy từ gốc worktree với Python và NumPy.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_bilinear
~~~

Chương trình kiểm tra bảy cặp NPZ và JSON mới, so với bản ghi gốc, chạy lại quyết định, tạo lại mười bảng và biểu đồ ngoại tuyến rồi yêu cầu kết quả khớp từng byte. Các tham chiếu SHA-256 của README và candidate_ledger.py ở bản kê trước được cập nhật khi thêm thử nghiệm thứ 13. Không thay dữ liệu, mã trích xuất hay bảng cũ. Kiểm tra cận AP bằng duyệt đủ 720 hoán vị sáu hàng của ví dụ có hòa điểm, lặp ở bốn dung sai. Kiểm tra Spearman với cách xếp hạng độc lập có lặp lại lớp.

## Tái lập từ cache trên Kaggle

Chuẩn bị bản sao riêng của repo với gói mã, dữ liệu, checksum, tệp giao thức và [cache Ext‑1](restore.md). Hai GPU là Tesla T4. Các lệnh dùng một tiến trình cho mỗi thiết bị. Không cần đưa tệp đặc trưng nặng về ổ D.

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
run_pair support sketch photo
run_pair support_ink even odd
run_pair mvp.bilinear transfer base
CUDA_VISIBLE_DEVICES=0 python -m "$pkg.support_bound" "$base"
~~~

Sao chép bảy cặp tệp mới ở results vào bản sao kiểm tra đã có kết quả cũ, lần lượt gồm support-sketch, support-photo, support-ink-even, support-ink-odd, bilinear-transfer, bilinear-base và support-bound. Giữ tệp gốc riêng, đối chiếu mảng theo tên, chỉ số và giá trị. Thời gian và mức cấp phát GPU trong JSON có thể thay đổi. Cần giữ đúng mã nguồn khớp với các SHA-256 trong JSON. Trên GPU, bước support kiểm tra hàng đầu bằng vòng lặp NumPy, support_ink kiểm tra tổng theo vị trí và support_bound đối chiếu bằng đếm trực tiếp.

Các lệnh CPU thành phần để tạo bảng và biểu đồ từ các bản ghi trong đúng đường dẫn gồm

~~~powershell
python -m experiments.ext1_visual_error_audit.support_report
python -m experiments.ext1_visual_error_audit.support_ink_report
python -m experiments.ext1_visual_error_audit.bilinear_report
python -m experiments.ext1_visual_error_audit.support_link
python -m experiments.ext1_visual_error_audit.support_figure
python -m experiments.ext1_visual_error_audit.candidate_ledger
~~~

Kiểm tra giao diện trong Chrome ở chiều rộng 1.190 và 390 pixel. Cả hai chiều hiển thị đủ 25 lớp, chuyển tín hiệu, đổi nửa nguồn và chọn lớp bằng bàn phím. Tệp HTML nhúng số liệu và mã vẽ nên xem được khi không có Internet.

[Chẩn đoán và giới hạn](support.md) · [Kết quả và nguồn](bilinear-results.md) · [Biểu đồ](support.html) · [Trình kiểm tra CPU](../../../experiments/ext1_visual_error_audit/verify_bilinear.py)
