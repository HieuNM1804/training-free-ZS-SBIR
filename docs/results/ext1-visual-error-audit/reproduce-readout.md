# Tái lập phân tích đầu đọc và hai thí nghiệm cuối

Các thí nghiệm mới dùng cùng bộ nhớ tạm của [đợt trước](reproduce-transfer.md), trên phiên Kaggle hai Tesla T4. Không cần tải thêm dữ liệu. Lấy mã trong thư mục làm việc hiện có. Các nhánh thăm dò đã tạo trước khi triển khai, cùng mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Mã và số liệu chưa commit, dùng lại một worktree để giảm dung lượng ổ D.

| Nhánh khi chạy | Phép đo | Tệp trong [thư mục kết quả](results) |
|---|---|---|
| research/readout-contrast-audit | Tách đầu đọc trên thứ hạng cũ | readout-parts |
| research/selective-dc-readout | Mức giữ lại phần đọc đều theo độ chọn lọc | dc-base, dc-transfer |
| research/penultimate-key-value | Tách hai đường truyền của MLP 11 | kv-base, kv-transfer |

## Chấm từ đầu trên Kaggle

Chuẩn bị dữ liệu bằng [quy trình phục hồi](restore.md). Ngoài bộ nhớ tạm về value và attention, cần có các tệp trajectory-sketch và trajectory-photo do bước trajectory trong quy trình của đợt trước tạo. Đặt các kế hoạch trước khi chạy đúng đường dẫn của repository. Chạy trong thư mục riêng để bảo toàn bản gốc. Mỗi cặp lệnh phải kết thúc trước bước tiếp theo.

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
run_pair readout_parts sketch photo
CUDA_VISIBLE_DEVICES=0 python -m "$pkg.readout_accounting" "$base"
run_pair mvp.dc sketch photo
run_pair mvp.dc_eval transfer base
run_pair mvp.kv sketch photo
run_pair mvp.kv_eval transfer base
~~~

Đưa năm cặp NPZ và JSON tạo mới về bản sao kiểm tra của thư mục kết quả. Không dùng dữ liệu seen hoặc text trong phần mã hóa. Trong khi khôi phục bảng đối chiếu, mã CPU đọc lại hai mốc lịch sử để đo chênh lệch sau xếp hạng.

## Kiểm tra các bảng trên máy cục bộ

Để tái tạo và kiểm tra trọn bộ tám bảng, chạy `python -m experiments.ext1_visual_error_audit.verify_readout`. Phép kiểm tra này so sánh từng tệp với [danh sách SHA-256 của lượt này](readout-sha256.txt) và danh sách của đợt trước. Dòng băm README trong danh sách cũ đã được cập nhật theo mục lục mới, toàn bộ 73 mục còn lại của đợt trước giữ nguyên. Các lệnh dưới đây có thể chạy riêng khi cần kiểm tra từng phép đo.

~~~powershell
python -m experiments.ext1_visual_error_audit.readout_report
python -m experiments.ext1_visual_error_audit.dc_report
python -m experiments.ext1_visual_error_audit.kv_report
python -m experiments.ext1_visual_error_audit.candidate_ledger
python -m experiments.ext1_visual_error_audit.verify
~~~

Bảng [tổng hợp mười ứng viên](candidates-10.csv) dùng từng phương pháp chính đã định trước, chỉ áp dụng ngưỡng điểm và điều kiện bootstrap so với hai mốc. Đọc [kế hoạch DC](dc-protocol.md) và [kế hoạch key–value](kv-protocol.md) để biết các điều kiện riêng kiểm chứng cơ chế. Không chọn bất kỳ đối chứng nào làm phương pháp chính sau khi xem kết quả.
