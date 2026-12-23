# Kiểm tra các ngưỡng đảo hạng

Thí nghiệm trên nhánh research/query-shift-identification, commit nền e04f01ef40504c31c564b8cfdf6853175ac83488 cùng bản làm việc trong [bản kê kiểm tra](shift-size-sha256.txt). Chỉ cập nhật tham chiếu SHA-256 của README và chuỗi bản kê dẫn đến nó. Giữ nguyên đặc trưng và kết quả thô trước đó.

## Dựng lại ba bảng trên máy local

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_shift_size
~~~

[Trình kiểm tra](../../../experiments/ext1_visual_error_audit/verify_shift_size.py) đối chiếu nguyên mảng AP và cosine ảnh nguồn, xác nhận chi phí từng cặp lớp bằng số liệu đã chốt và tính lại tổng từ bốn nhóm loại trừ nhau. [Phân tích](../../../experiments/ext1_visual_error_audit/shift_size_report.py) dùng bootstrap ghép theo 25 lớp truy vấn, 50.000 lần seed 42. Không lấy mẫu lại từng sketch độc lập. Mỗi lần bootstrap cộng chi phí rồi mới chia tỷ lệ.

## Tái lập trên hai GPU

Chuẩn bị một bản sao riêng có mã, kế hoạch và các tensor giống [phép kiểm tra thứ tự trước đó](reproduce-gain.md). Chương trình đọc các tệp JSON và tensor broadcast của cả hai miền, broadcast-bias và affine của sketch cùng phân hoạch nguồn trong individual-sketch. Chạy từ thư mục gốc worktree.

~~~sh
set -eu
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit.shift_size
CUDA_VISIBLE_DEVICES=0 python -m "$pkg" uniform "$base" &
p0=$!
CUDA_VISIBLE_DEVICES=1 python -m "$pkg" original "$base" &
p1=$!
wait "$p0"
wait "$p1"
~~~

So sánh riêng hai cặp tệp shift-size-uniform và shift-size-original của results. [Phép đếm GPU](../../../experiments/ext1_visual_error_audit/shift_size.py) tính lại điểm từng ảnh và hạng đầy đủ ở từng trạng thái. Sau khi xếp hạng mới đưa các hàng cùng lớp về gần nhau trong bộ nhớ để đo thay đổi biên. Mỗi ô đếm trong GPU không vượt số photo của lớp, tối đa 800. Các ô được cộng bằng số nguyên 64 bit hoặc nhân chi phí bằng số thực 64 bit.

Mỗi GPU tự kiểm tra dữ liệu giả lập có điểm hòa, so tất cả cặp của một truy vấn thật ở các lớp có chỉ số 0, 12 và 24 của từng phép thay đổi, xác nhận tách nguồn và kiểm tra cách lấy trung bình của 23 lớp khác. Không dùng kết quả đo được để thay thứ tự trước hay sau can thiệp.

[Giao thức](shift-size-protocol.md) · [Kết quả](shift-size.md)
