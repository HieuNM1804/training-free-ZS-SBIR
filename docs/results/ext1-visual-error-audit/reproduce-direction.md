# Tái lập các chẩn đoán và phép thử thứ 14

Tất cả cùng mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Mã và kết quả thăm dò nằm trong cùng worktree, chưa được commit. Cần giữ các tệp theo [bản kê SHA-256](direction-sha256.txt) và bản kê trước đó. Commit nền riêng lẻ không chứa các thay đổi đang thử.

| Phân tích | Nhánh khởi tạo trước khi thực hiện | Các tệp đầu ra ở results |
|---|---|---|
| [Phân rã theo hướng và cặp ô](direction.md) | research/paired-direction-audit | direction-ends, direction-parts, direction-pairs-matched, direction-pairs-inverted |
| [Cơ sở trực chuẩn](coordinates.md) | research/frozen-coordinates-audit | coordinates-hadamard, coordinates-haar |
| [Trục đặc trưng](axis-protocol.md) | research/axis-burden-audit | axis-hadamard, axis-haar |
| [Chuẩn cột theo ảnh](routed-results.md) | research/routed-weight-norm | routed-transfer, routed-base |
| [Tách độ phân biệt và căn chỉnh](crossed.md) | research/crossed-class-distances | crossed-vectors, crossed-matrices |
| [Đóng góp của nhóm photo cũ](cohort.md) | research/crossed-class-distances | cohort-vectors, cohort-matrices |

## Kiểm tra bản ghi trên CPU

Dùng Python và NumPy từ gốc worktree. Lệnh dưới đọc 14 cặp NPZ và JSON, so với các phép đo trên Ext‑1 trước đó, chạy lại đối chiếu theo cụm lớp, tạo lại 19 bảng CSV và kiểm tra mã băm trước và sau. Kiểm tra độc lập phép tách theo cặp và công thức chuẩn hóa trên ma trận sinh với seed 42. Các ví dụ này không đi qua bộ truy hồi. Các đường dẫn README và candidate_ledger.py trong bản kê cũ đã cập nhật khi thêm ứng viên 14. Các đầu vào đã khóa và bảng 9 đến 13 được giữ nguyên.

~~~powershell
python -m experiments.ext1_visual_error_audit.verify_direction
~~~

## Tái tạo số liệu trên hai GPU T4

Dùng một bản sao riêng gồm mã của worktree và các kế hoạch thí nghiệm. [Khôi phục cache Ext‑1](restore.md) trước khi chạy. Đặt đúng đường dẫn mã nguồn và tệp cấu hình so với gốc repo. Dùng cùng phiên bản thư viện và cùng cách chia lô để đối chiếu thứ hạng tại các cặp có điểm sát nhau. Thực hiện lần lượt các bước sau, mỗi bước dùng hai tiến trình.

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
run_pair direction ends parts
run_pair direction_pairs matched inverted
run_pair coordinates hadamard haar
run_pair axis hadamard haar
run_pair mvp.routed transfer base
run_pair crossed vectors matrices
run_pair cohort vectors matrices
~~~

Chép các cặp tệp đã liệt kê về bản sao kiểm chứng của [thư mục kết quả](results), tách khỏi bản gốc. Để so với các thí nghiệm cũ cần có bản ghi cũ trong cùng thư mục kiểm chứng. Mỗi JSON lưu nhánh, commit nền, thiết bị, seed, mã băm nguồn, phương thức và chỉ mục. Tệp coordinates lưu cả cơ sở 512 × 512 để kiểm tra ma trận và tránh khác biệt phép QR giữa các môi trường.

Các lệnh phân tích riêng trên CPU gồm

~~~powershell
python -m experiments.ext1_visual_error_audit.direction_report
python -m experiments.ext1_visual_error_audit.direction_pair_report
python -m experiments.ext1_visual_error_audit.coordinates_report
python -m experiments.ext1_visual_error_audit.axis_report
python -m experiments.ext1_visual_error_audit.routed_report
python -m experiments.ext1_visual_error_audit.crossed_report
python -m experiments.ext1_visual_error_audit.cohort_report
python -m experiments.ext1_visual_error_audit.candidate_ledger
~~~

Giao thức chỉ dùng Sketchy Ext‑1. Tất cả chỉ số AP, P@100 và tỷ lệ tìm đúng nguồn được tính trên đủ 17.100 photo, kể cả các hàng trùng. Các kết quả theo ảnh nguồn, lớp, cặp và chỉ số chẩn đoán không dùng để chọn chiều hoặc biến đổi ảnh khi truy hồi.

[Mã kiểm chứng](../../../experiments/ext1_visual_error_audit/verify_direction.py) · [Bảng các ứng viên](candidates-14.csv) · [Lần thử trước](reproduce-bilinear.md)
