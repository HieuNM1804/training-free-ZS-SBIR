# Thử nghiệm phân phối attention vào tiền tố câu

23/12/2026 · research/paired-prefix-conditional · Ext‑1 phát triển · [Kế hoạch](role_eotpair-plan.md) · [Mã B1](../../../experiments/ext1_pair_replay/role_beotpair.py) · [Mã Z](../../../experiments/ext1_pair_replay/role_neotpair.py) · [Log một phần](role_eotpair-partial.txt)

Đồng bộ tỷ lệ đọc năm token tiền tố giữa hai prompt của cùng tên, không thay đổi tổng attention vào nhóm này. B1 từ 68,803 xuống 68,737, Z từ 75,101 xuống 74,860 dù cosine hai prompt tăng từ 0,889 lên 0,911 và từ 0,887 lên 0,906. Đây là độ gần giữa hai prompt text. Chưa đo được độ gần giữa hai miền ảnh từ phép này. B1 ghép sai tên cho cosine 0,911, mAP 68,560. Không qua ngưỡng giữ lại. Không điều chỉnh thêm.

Log ghi B1 kết thúc với mã 0. Bridge mất kết nối sau dòng điểm chính Z, trước khi tải tệp từng truy vấn cả hai hệ. Trạng thái hoàn thành của Z chưa rõ. Không báo CI hoặc đối chứng ghép sai Z. Chỉ dùng số từ log để loại phương án, không xếp kết quả này vào bảng xác nhận.
