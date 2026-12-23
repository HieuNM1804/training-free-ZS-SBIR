# Độ thu hút của tên từ chính từ điển

23/12/2026 · Ext‑1 phát triển · `research/leave-out-word-hubs` nền `4922e206` · hai T4 · [Giả thuyết](role_texthub-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_btexthub.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_texthub_report.py) · [Kết quả](role_texthub.txt).

| Điểm mAP | B1 | Z |
|---|---:|---:|
| Gốc |68,80|75,10|
| Giảm trọng số theo độ thu hút khi che tên gốc |67,88|74,98|
| Hoán vị trọng số |67,90|74,65|
| Cho phép tự khớp |68,80|74,90|

Loại trên cả hai hệ theo ngưỡng đã định. Tần suất một từ được chọn khi che tên gốc phụ thuộc hình học của các tên khác. Can thiệp kiểm tra việc dùng tần suất đó để giảm trọng số ở sketch. Chưa thể dùng một kết quả âm để phủ nhận hiện tượng từ đa nghĩa. Phép thử chỉ dùng 601 tên cho B1 và 32.875 từ cho Z. Mỗi từ điển được tính riêng một lần theo lô, chi phí thời gian bậc hai theo số từ. Không cần thống kê gallery khi trích xuất đặc trưng. Không dùng Ext‑2 hoặc TU trong vòng này.
