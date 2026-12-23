# Tái lập phép tách thông điệp attention theo nguồn

Nhánh research/broadcast-sources, commit nền e04f01ef40504c31c564b8cfdf6853175ac83488. Mã thăm dò và số liệu lưu trong worktree. Đối chiếu [bản kê](broadcast-sha256.txt) để kiểm tra phiên bản. [Thiết kế gốc](broadcast-protocol.md) và [thiết kế tách CLS](broadcast-cls-protocol.md) cùng [phép tách bias](broadcast-bias-protocol.md) được khóa trước khi chạy các can thiệp tương ứng. Chỉ dùng Sketchy Ext‑1.

## Chạy lại trên hai T4 của Kaggle

Tạo một bản sao riêng của mã, tệp kế hoạch và cache như trong [thử nghiệm 17](reproduce-paths.md). Chạy đến khi có các tensor paths-sketch và paths-photo với JSON trong audit. Tệp có nhãn phục vụ đánh giá chỉ dùng sau khi đã tạo đặc trưng. Mỗi tác vụ xử lý độc lập một phía với batch 64 gồm các ảnh được mã hóa riêng. Có thể chạy chấm nhóm đầu tiên và trích xuất nhóm thứ hai đồng thời sau khi hoàn tất nhóm đầu tiên.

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
run_pair broadcast sketch photo
run_pair broadcast_eval base transfer
run_pair broadcast_cls sketch photo
run_pair broadcast_cls_eval base transfer
run_pair broadcast_bias sketch photo
run_pair broadcast_bias_eval base transfer
run_pair broadcast_joint base transfer
~~~

Đối chiếu riêng tám cặp NPZ và JSON trong results, gồm broadcast-base, broadcast-transfer, broadcast-cls-base, broadcast-cls-transfer, broadcast-bias-base, broadcast-bias-transfer, broadcast-joint-base và broadcast-joint-transfer. Với ba phép tách đầu tiên, nhóm base thay sketch và nhóm transfer thay photo. [Đối chiếu đồng thời](broadcast-joint-protocol.md) chia các cặp theo tác vụ, lấy lại ba cặp đã có và chấm năm cặp còn lại. Chỉ so các tệp ở cùng phiên bản đầu vào. Dùng khóa SHA trong JSON để kiểm tra nguồn mã và dữ liệu. Chương trình tính lại AP bằng trình đánh giá từng truy vấn ở các lô kiểm tra cách 4.096 truy vấn.

## Kiểm tra trên máy local

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_broadcast
~~~

Chương trình dựng lại bảng từ các kết quả từng truy vấn lưu trên đĩa, kiểm tra số ảnh và chỉ số, kiểm tra các giá trị đầu mút với lần trước, đồng nhất thức từng truy vấn, mối quan hệ giữa hai phân rã và tính nguyên vẹn các tệp. Chỉ cần NumPy đối với phần tính lại bảng. [Mã chấm cặp](../../../experiments/ext1_visual_error_audit/mvp/broadcast_joint.py) và [phân tích hai miền](../../../experiments/ext1_visual_error_audit/broadcast_joint_report.py) dùng lại nguyên vẹn các vector đã trích xuất. Thực nghiệm dùng seed 42, CLIP ViT‑B/32 đóng băng và quy trình đánh giá cũ. Không thay đổi quy tắc xử lý chỉ số trùng.

Trong lần chạy tách CLS đầu tiên, mã kiểm tra cố đọc hai đầu mút từ danh sách tám cấu hình mới, dẫn đến KeyError ở lô đầu. Đã đổi sang so trực tiếp vector trong lô với bản cũ và chạy lại đầy đủ từ đầu. Không có điểm từ lần chạy lỗi.

[Tách U, G, R](../../../experiments/ext1_visual_error_audit/mvp/broadcast.py) · [Tách C và P](../../../experiments/ext1_visual_error_audit/mvp/broadcast_cls.py) · [Tách B và Z](../../../experiments/ext1_visual_error_audit/mvp/broadcast_bias.py) · [Phân bổ ba phần](../../../experiments/ext1_visual_error_audit/broadcast_report.py) · [Phân bổ lồng nhau](../../../experiments/ext1_visual_error_audit/broadcast_cls_report.py) · [Kết quả](broadcast-results.md)
