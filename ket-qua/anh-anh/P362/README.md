# P362 · Cùng một thứ hạng, hai độ sâu chấm

Trên 1.000 / 840 sketch của P350, DD có AP@all 76,423 / 67,732 và AP@200 82,061 / 74,508. Chỉ cột @all Ext-1 và @200 Ext-2 theo giao thức chính. Mọi phần AP mất ở độ sâu gốc khớp P361 trong 1e-9. Ở cả hai độ sâu dùng chung thứ hạng, giữ nguyên top 200 theo KD gốc của Ext-2.

Với AP@all, 62,06% / 65,86% phần mất do lớp thua phép so từ P360. Ở AP@200 tỷ lệ là 28,27% / 36,25%. Sau khi chỉ tính phần có thể gán cho đối thủ, mức giảm vẫn còn 11,55 [3,96, 18,59] / 21,29 [14,79, 26,81] điểm phần trăm. Đổi sang dot trực tiếp cũng cho cùng kết luận. Vì vậy cần phân biệt lỗi chen vào đầu danh sách với lỗi nhiều photo đúng bị đẩy sâu. Đây là chẩn đoán có nhãn trên mẫu phát triển. Chưa xác định cơ chế bên trong CLIP từ phép so này.

Chạy launch.py, fetch.py, report.py sau P361. Xem depth.csv. CI ghép lớp 10.000 lượt seed 42, lấy tỷ số tổng sau khi lấy mẫu lại. Không cộng điểm hai độ sâu.
