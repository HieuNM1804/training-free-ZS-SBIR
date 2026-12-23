# Tái lập phân tích photo và phép thử thứ 12

Hai thí nghiệm cùng dùng mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Phân tích dùng nhánh research/paired-photo-burden, thử nghiệm trung bình hướng dùng research/angular-categorical-read. Các thay đổi thăm dò vẫn nằm trong worktree. Cần lưu cả mã đang có và tệp kết quả theo bản kê, vì riêng commit nền chưa chứa chúng.

## Kiểm chứng cục bộ

Từ gốc worktree, chạy với Python và NumPy.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_angular
~~~

Lệnh kiểm tra bốn cặp JSON và NPZ, so chỉ số với fixed-prefix, tính lại sáu bảng rồi đối chiếu SHA-256 trước và sau. Lệnh còn kiểm tra [bản kê mới](angular-sha256.txt) và ba bản kê trước. Chỉ mục README và chương trình tổng hợp candidate_ledger.py được cập nhật để thêm hàng thứ 12. Giữ nguyên các bảng 9, 10, 11 và toàn bộ đầu vào các lần trước. Để kiểm tra truy vết mà không tạo bảng có thể dùng `python -m experiments.ext1_visual_error_audit.verify`.

## Tạo lại bốn bản ghi trên Kaggle

Dùng một bản sao làm việc riêng. Tải các gói mã trong repo lên Kaggle, đặt đúng cấu trúc đường dẫn cho kế hoạch thí nghiệm, dữ liệu, checkpoint và các script. [Khôi phục cache Ext‑1](restore.md) ở cả hai miền trước khi chạy. Dùng đúng evaluator và tên các hàng đã khóa. Hai tiến trình chạy song song trên hai Tesla T4 với seed 42.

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
run_pair burden cost quality
run_pair mvp.angular sketch photo
run_pair mvp.angular_eval transfer base
~~~

Lấy về bốn cặp tệp từ thư mục results trên Kaggle gồm burden-cost, burden-quality, angular-base, angular-transfer. Dùng một thư mục so sánh riêng để giữ nguyên tệp của lần đầu. Đối chiếu các mảng theo đúng tên, thứ tự, kiểu và giá trị. Các trường thời gian trong JSON có thể khác. Các lệnh CPU tương ứng trong worktree đã có số liệu những đợt trước gồm

~~~powershell
python -m experiments.ext1_visual_error_audit.burden_report
python -m experiments.ext1_visual_error_audit.burden_overlap
python -m experiments.ext1_visual_error_audit.angular_report
python -m experiments.ext1_visual_error_audit.candidate_ledger
~~~

## Kiểm tra lặp lại

Chạy hai lần cả trích xuất đặc trưng từ cache lẫn truy hồi cho sáu cấu hình trung bình hướng và đối chứng. Lần sau chỉ thêm điều kiện kiểm tra 12 head × 49 patch × 64 chiều. Hai lần có 14.179 truy vấn cùng 17.100 photo. So từng mảng kết quả bằng NumPy rồi so cả hai tệp NPZ theo SHA-256. [Nhật ký đối chiếu](angular-replay.json) giữ mã băm hai phiên bản script và bốn mã băm kết quả. Cả hai cặp tệp đều trùng từng byte. Đây là phép thử tái lập từ cùng cache, không đo độ ổn định khi đổi dữ liệu hay checkpoint.

Lần chạy lại mất 16,28 giây cho sketch và 20,68 giây cho photo trên hai T4 ở bước tính đặc trưng từ bảng value. Bộ đếm bắt đầu sau khi nạp cache và dựng lưới tích phân. Không tính phần chạy ViT, xếp hạng hay vận chuyển số liệu.

[Chẩn đoán](burden.md) · [Kết quả](angular-results.md) · [Mã kiểm chứng](../../../experiments/ext1_visual_error_audit/verify_angular.py)
