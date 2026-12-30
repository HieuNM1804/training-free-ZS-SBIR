# P1098 | Đối chứng câu cùng độ dài

Trong nhóm ban đầu đoán đúng từ đầu tiên, dùng object thay Y giữ tên đúng ở top 32 trên cả 267 / 105 sketch. Cố định từ đứng đầu làm tỷ lệ còn 0,75% / 0%. Cần tách ảnh hưởng của việc cố định Y khỏi việc chọn chính từ đứng đầu.

Hậu kiểm trên mẫu P1066 qua research.ipynb. Không có mAP mới. Dùng collect.py với cache P1066, P1078, P1097 nếu đã chạy. Chạy audit.py --v114 <V114/full1> cùng các P lân cận. Bootstrap lớp 10.000 lần seed 42. Xem plan.md và summary.csv.
