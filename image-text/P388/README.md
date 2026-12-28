# P388 · Giữ ngoài từng lớp khi so ưu tiên giữa hai từ

Trên các cặp có mặt ở lớp khác, dùng chênh AP của từ trong lớp khác để dự báo ưu tiên ở lớp giữ ngoài, hai nửa gallery đổi vai. Độ chính xác 39,717% [36,297, 43,055] / 24,874% [20,188, 29,680]. Thứ tự DD trên cùng các cặp đạt 65,664% / 60,955%. Khối lượng có thể kiểm tra là 52,99% / 61,52%. Trong nhóm ngoài 512, độ chính xác là 45,099% / 38,765%, DD đạt 50,993% / 50,917%. Loại cặp chứa tên các lớp cho kết quả cùng chiều.

Chẩn đoán có nhãn, không phải điểm mAP. Chạy report.py trên P289, P301 và P302. CI bootstrap theo lớp có điều kiện trên các dự đoán. Cặp có tổng trọng số 0 không đóng góp. Phép kiểm tra chéo giữ 14.178 / 12.692 truy vấn có cặp đủ điều kiện ở cả hai nửa. Chưa loại trừ ảnh hưởng của quy tắc giữ ngoài lớp. Việc tráo ở P389 chỉ dùng hậu kiểm.
