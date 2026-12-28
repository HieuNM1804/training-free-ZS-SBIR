# P364 · Phân rã hướng lỗi trên hai nửa gallery

Sau chiếu lên 22 hướng từ đầu của mỗi sketch, chênh giữa đóng góp của photo sai và đúng ở độ sâu toàn gallery là +21,28 [11,34, 30,87] / +26,87 [14,73, 40,30] trên thang 100 lần tích vô hướng. Ở độ sâu 100 trên mỗi nửa, chênh −16,11 [−25,15, −8,29] / +18,00 [−8,10, 45,69]. Độ sâu này chỉ còn 243 / 456 sketch có cặp đảo ở cả hai nửa. Chưa thể suy ra tác động của độ sâu khi thành phần mẫu cũng thay đổi. Thang đo này không phải mAP. Cơ chế khử nhiễu tổng quát chưa qua tiêu chí.

Đối chứng tráo chung ID từ trong phép chiếu hạ mức trùng hướng ở độ sâu toàn gallery 18,73 / 13,62 điểm. Tổng bốn phần tái hiện P363 trong 1,1e-6 trước nhân 100. Chạy launch.py, fetch.py, report.py theo P363. Nhãn chỉ dùng hậu kiểm. Xem parts.csv.

### Kiểm tra lại trên cùng tập sketch

Đối chứng bổ sung sau khi có kết quả P364. Giữ đúng 243 / 456 sketch có cặp đảo hạng trong cả hai nửa ở cả hai độ sâu. Chênh lệch đóng góp photo sai trừ đúng, khi đổi từ toàn bộ sang 100 hạng, thay đổi −23,14 [−34,75, −13,66] / −8,21 [−27,54, 9,78]. Khi trừ thêm đối chứng tráo ID, thay đổi −12,16 [−22,24, −4,27] / −3,13 [−19,05, 10,40]. Không đủ chứng cứ cho cùng cơ chế ở hai split. Chạy `python -B ket-qua/anh-anh/P364/matched.py` để tái lập [bảng ghép](matched.csv).
