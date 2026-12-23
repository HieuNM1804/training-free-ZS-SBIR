# Tái lập hai phép chuyển từ công trình đã công bố và các phép đo Ext‑1

## Kiểm tra cục bộ không cần GPU

Tại gốc bản làm việc, cần Python và NumPy. Đọc dữ liệu từng truy vấn, kiểm tra hash, khôi phục các đối chiếu ghép cặp và xuất lại bảng CSV.

~~~powershell
python -m experiments.ext1_visual_error_audit.csa_report
python -m experiments.ext1_visual_error_audit.covariance_report
python -m experiments.ext1_visual_error_audit.gap_report
python -m experiments.ext1_visual_error_audit.orientation_report
python -m experiments.ext1_visual_error_audit.disjoint_report
python -m experiments.ext1_visual_error_audit.relations_report
python -m experiments.ext1_visual_error_audit.geometry_figure
python -m experiments.ext1_visual_error_audit.gmp_report
python -m experiments.ext1_visual_error_audit.verify
~~~

Kiểm tra toàn bộ bảng trên một bản đã có sẵn kết quả bằng `python -m experiments.ext1_visual_error_audit.verify_transfer`. Lệnh này chạy lại các báo cáo và biểu đồ, đối chiếu hash của các bảng trước và sau, kiểm tra đủ các cặp đối chứng rồi xác nhận 11 bản kê mới. Dùng `python -m experiments.ext1_visual_error_audit.verify` nếu chỉ cần đọc, không tạo lại tệp.

Hai báo cáo chuyển cơ chế dùng chung [mã đối chiếu](../../../experiments/ext1_visual_error_audit/transfer_report.py). Đã kiểm tra các bảng trước và sau khi dùng chung mã. Cả hai đều trả về quyết định loại. Không cần kết nối Kaggle để kiểm tra các bảng lưu sẵn.

[Danh sách SHA-256](transfer-sha256.txt) đối chiếu các tệp mã, kế hoạch và kết quả mới trong thư mục làm việc. Đường dẫn tính từ gốc worktree. Không tự động viết lại danh sách này trong khi kiểm tra.

## Tái tạo từ trọng số trên Kaggle

Các lệnh bên dưới chạy trong thư mục riêng của phiên Kaggle, sau các bước tạo dữ liệu đầu vào và kiểm tra cache [đã mô tả ở đây](restore.md). Dùng Python, PyTorch, NumPy, threadpoolctl và các phụ thuộc của encoder, trình đọc và evaluator trong dự án. Dùng cùng mã nguồn cục bộ cùng kế hoạch đi kèm. Lưu tệp mới vào thư mục riêng để không ghi đè bản gốc. Các lệnh ghi vào results và audit bên trong thư mục chạy trên Kaggle.

Bản làm việc dùng lại một thư mục Git để tránh nhân bản dữ liệu trên ổ D. Ba nhánh cục bộ có chung commit nền e04f01ef40504c31c564b8cfdf6853175ac83488. Nhánh ở mỗi dòng của bảng dưới là nơi đã khởi chạy công việc, không phải commit đã đóng gói toàn bộ mã thăm dò. Mã và các kết quả chưa commit nằm trong cùng thư mục hiện hành. Clone riêng commit nền sẽ thiếu các tệp này. SHA-256 của mã chạy và kế hoạch được lưu theo từng bản kê.

| Nhánh lúc chạy | Tệp kết quả chính trong [thư mục kết quả](results) |
|---|---|
| research/sbir-csa-moments | csa-base và csa-transfer |
| research/sbir-gate-covariance | gate-covariance, gap-cls, gap-patch, orientation-cls, orientation-patch, disjoint-cls và disjoint-patch |
| research/sbir-mass-gmp | gmp-base và gmp-transfer |

Trong mỗi cặp lệnh độc lập dùng GPU 0 và 1. Chờ đủ hai tác vụ trước bước kế tiếp. Biến trước là mã nền khi tạo bảng theo tầng. Biến sau là mã nền của các phép đo mới.

~~~sh
set -eu
prev=fed4f27c90b77c10b4a7eb015e2345153b00fa40
base=e04f01ef40504c31c564b8cfdf6853175ac83488
pkg=experiments.ext1_visual_error_audit

per_pair() {
    CUDA_VISIBLE_DEVICES=0 python -m "$pkg.$1" "$2" "$4" &
    p0=$!
    CUDA_VISIBLE_DEVICES=1 python -m "$pkg.$1" "$3" "$4" &
    p1=$!
    wait "$p0"
    wait "$p1"
}

per_pair trajectory sketch photo "$prev"
per_pair mvp.csa sketch photo "$base"
per_pair mvp.csa_eval transfer base "$base"
per_pair covariance sketch photo "$base"
CUDA_VISIBLE_DEVICES=0 python -m "$pkg.covariance_scores" "$base"
per_pair gap patch cls "$base"
per_pair orientation patch cls "$base"
per_pair disjoint patch cls "$base"
per_pair mvp.gmp sketch photo "$base"
per_pair mvp.gmp_eval transfer base "$base"
~~~

Đưa mười một cặp NPZ và JSON nêu trong bảng về thư mục docs/results/ext1-visual-error-audit/results của một bản sao kiểm tra rồi chạy các lệnh cục bộ. Dữ liệu tham chiếu gốc gồm các bảng zero, recorded, full-source, head-accounting, distinction-cls và explicit-sketchy_1. Không đưa các tham chiếu lịch sử có text hoặc ảnh seen vào bất kỳ phép mã hóa mới nào. Đúng 14.179 sketch và 17.100 photo, seed 42, cùng thứ tự SHA-256. Việc ghi lại NPZ có thể khác hash giữa các môi trường. Đối chiếu số liệu theo ID truy vấn cùng với việc kiểm tra hash từng bản.
