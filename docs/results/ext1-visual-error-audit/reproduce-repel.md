# Tái lập tương tác đẩy từ CLS tới patch

Nhánh research/repelling-cls-edge dùng commit nền e04f01ef40504c31c564b8cfdf6853175ac83488, cùng bản làm việc có [bản kê](repel-sha256.txt). Thêm ứng viên 19 chỉ làm thay đổi tham chiếu README, chương trình lập danh sách ứng viên và các tham chiếu giữa bản kê. Không thay kết quả đã khóa của các thí nghiệm cũ.

## Tính lại và kiểm tra số liệu

Chạy từ gốc worktree với Python, NumPy và các kết quả đã lưu.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_repel
~~~

[Chương trình kiểm tra](../../../experiments/ext1_visual_error_audit/verify_repel.py) tính lại các bảng, kiểm tra đồng nhất thức hiệu chính, tương tác, điều kiện giữ, điểm tham chiếu và thứ tự của 18 ứng viên trước. Mã kiểm tra chuỗi SHA-256, các đầu vào và thứ tự 14.179 sketch cùng 17.100 photo. Bảng ứng viên chung chỉ kiểm tra ngưỡng chính. Các so sánh bổ sung xác định tại [giao thức riêng](repel-protocol.md).

## Chạy lại trên Kaggle

Dùng bản sao riêng có đủ nguồn, tệp kế hoạch, checkpoint và cache như trong [phép tách theo nguồn](reproduce-broadcast.md). Cần bộ tensor broadcast-sketch và broadcast-photo cùng JSON trong audit. Các bảng của [phép tách giá trị](reproduce-broadcast.md) và [đầu đọc cũ](reproduce-paths.md) cũng phải có cho bước tính trên CPU. Các lệnh sau dùng hai T4 và seed 42.

~~~sh
set -eu
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit.mvp
run_pair() {
    CUDA_VISIBLE_DEVICES=0 python -m "$pkg.$1" "$2" "$base" &
    p0=$!
    CUDA_VISIBLE_DEVICES=1 python -m "$pkg.$1" "$3" "$base" &
    p1=$!
    wait "$p0"
    wait "$p1"
}
run_pair repel sketch photo
run_pair repel_eval base transfer
~~~

Giữ riêng hai cặp NPZ và JSON repel-base, repel-transfer trong results. Chương trình dùng 64 ảnh độc lập mỗi lô. [Hàm encode](../../../experiments/ext1_visual_error_audit/mvp/repel.py) nhận đầu vào của block 11 và áp dụng duy nhất phép đổi thông điệp. Hàm corners cùng tệp tính các đối chứng từ cùng tensor và so vector ứng viên khi xử lý một mình với khi đi theo lô. Các phép thay đổi đại số để kiểm tra tính bất biến chỉ áp dụng lên bảng value ở lô kiểm tra, không dùng kết quả biến đổi để truy hồi. Để kiểm tra lại thứ tự, nhóm base còn chấm lại đầu đọc fixed-prefix, so đến từng bản ghi AP, P@100, số ảnh đứng trước hoặc hòa với ảnh nguồn và cosine ảnh nguồn.

[Đánh giá GPU](../../../experiments/ext1_visual_error_audit/mvp/repel_eval.py) · [Phân tích CPU](../../../experiments/ext1_visual_error_audit/repel_report.py) · [Kết quả](repel-results.md)
