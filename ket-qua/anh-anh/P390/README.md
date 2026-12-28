# P390 · Mỗi lớp một phiếu, mỗi cặp cùng trọng số

Hậu kiểm. Giữ ngoài từng lớp và chấm chéo hai nửa gallery P302. Trên các cặp có mặt ở lớp khác, mỗi lớp bỏ một phiếu đạt 45,712% [43,571, 47,810] / 36,592% [32,989, 39,961]. DD trên cùng cặp đạt 61,076% / 57,986%. Khi tên thật đứng sau 512, phiếu từ lớp khác chỉ đạt 49,131% [47,937, 50,444] / 48,298% [46,128, 50,698]. Cả hai CI ở nhóm này chứa 50%. Việc thay trọng số làm thay mức hiệu ứng, đặc biệt ở Ext-2. Không có cơ sở áp một ưu tiên từ chung từ các lớp khác để sửa các ca khó.

Chạy report.py với đầu ra P289, P301 và P302. Loại cặp có AP hòa khỏi mẫu số, phiếu hòa nhận nửa điểm. Thống kê chính có 14.178 / 12.692 sketch đủ điều kiện. Seed 42, CI 95% lấy lại 10.000 lần theo cụm lớp với dự đoán cố định. Chỉ dùng nhãn hậu kiểm, không dùng làm mAP.
