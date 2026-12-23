# Tái lập can thiệp đường truyền block 11

Nhánh research/attention-write-or-control dùng commit nền e04f01ef40504c31c564b8cfdf6853175ac83488. Thử nghiệm chưa commit, cần giữ bản làm việc và các tệp trong [bản kê SHA-256](paths-sha256.txt). Đã cập nhật tham chiếu SHA-256 của README và candidate_ledger.py trong các bản kê cũ khi thêm ứng viên 17. Không thay đầu vào mô hình, kết quả thô hay số liệu của các thử nghiệm đã khóa.

## Kiểm tra tại máy local

Từ gốc worktree, Python và NumPy có thể tái tạo các bảng số từ bốn cặp JSON và NPZ và các đầu mút đã đo ở lần trước.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_paths
~~~

Lệnh so sánh chỉ mục, AP, P@100, thứ hạng và cosine ảnh nguồn ở các đầu mút với [kết quả lần 16](bypass-results.md), kiểm tra đồng nhất thức đóng góp mỗi đường rồi dựng lại bảng. Các lần thử trước được kiểm tra qua chuỗi bản kê và các chương trình verify_bypass, verify_correspondence, verify_direction, verify_bilinear, verify_angular, verify_origins, verify_readout và verify_transfer.

## Tái tạo trên hai T4

Dùng bản sao riêng có đầy đủ mã và tệp kế hoạch của các lần trước. [Khôi phục cache Ext‑1](restore.md), tái tạo trajectory ở cả hai miền và chạy đến bước mvp.bypass theo [hướng dẫn lần 16](reproduce-bypass.md) để có đầu mút dùng kiểm tra. Không dùng kết quả có nhãn hoặc ảnh đối tác để chọn đặc trưng. Các đầu ra đối chứng của lần trước chỉ dùng kiểm tra. Phần hình học cần thêm tệp individual-sketch.npz cùng JSON gốc trong results trên Kaggle. Xem [phân tích riêng từng ảnh](individual.md). Mỗi cặp lệnh dùng đồng thời hai T4.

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
run_pair mvp.paths sketch photo
run_pair mvp.paths_eval transfer base
run_pair paths_geometry sketch photo
~~~

Lưu riêng bốn cặp tệp paths-transfer, paths-base, paths-geometry-sketch và paths-geometry-photo từ results của bản chạy. Không ghi đè lên bản đã khóa. So sánh các mảng với cùng bản ghi đầu vào của repository. Transfer thay phía photo. Base thay phía sketch. Tên các nhóm là quy ước lưu kết quả. Mỗi nhóm có bốn trạng thái 00, 01, 10, 11. Hai chữ số chỉ đường attention trực tiếp và đường đi vào MLP theo thứ tự đó.

Để đối chiếu phép đo hình học cần thêm crossed-vectors và reversal-sketch trong thư mục results trên máy kiểm tra. Trình kiểm tra so lại ma trận Gram, năng lượng sai lệch, phân hoạch nguồn và điểm từng cặp sketch–ảnh nguồn.

~~~powershell
python -m experiments.ext1_visual_error_audit.paths_report
python -m experiments.ext1_visual_error_audit.paths_geometry_report
python -m experiments.ext1_visual_error_audit.candidate_ledger
~~~

[Giao thức](paths-protocol.md) · [Kết quả](paths-results.md) · [Mã GPU](../../../experiments/ext1_visual_error_audit/mvp/paths.py) · [Đánh giá](../../../experiments/ext1_visual_error_audit/mvp/paths_eval.py) · [Mã CPU](../../../experiments/ext1_visual_error_audit/verify_paths.py)
