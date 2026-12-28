# P316 · Bảo vệ từ trên toàn gallery

Chỉ chẩn đoán có nhãn. Dùng một nửa ảnh để tìm cụm từ sai, chấm trên toàn bộ ảnh, đảo chiều và lấy trung bình từng sketch. Có chồng lặp ảnh nên không dùng để xác nhận tổng quát hóa. Các thống kê về can thiệp lưu trong P315 và P316 khớp. Kiểm tra với evaluator trên hai dòng đầu của mỗi cấu hình. Không xác nhận từng phần tử mặt nạ, hai chương trình dùng lại cùng logic và seed.

| Phép đo | Ext‑1 | Ext‑2 |
|---|---:|---:|
| DD | 76,251 | 74,527 |
| Xóa cùng lượng và cùng từ mạnh nhất, chọn phần còn lại ngẫu nhiên | 76,440 | 75,837 |
| Đối chứng trên có bảo vệ từ đúng | 77,897 | 79,805 |
| Xóa cụm sai dùng đáp án | 78,298 | 80,563 |

Bảo vệ từ đúng tăng 1,457 [1,049, 1,888] và 3,967 [2,426, 6,117]. Xóa đúng cụm so với bảo vệ tăng thêm 0,401 và 0,758. Riêng 1.630 sketch thiếu tên ở Ext‑2 đóng góp khoảng 1,55 trong 3,97 điểm bảo vệ. Trên nhóm có tên trong 32 từ, hiệu ứng bảo vệ các từ khác trừ bảo vệ tên là −0,833 [−1,621, −0,191] và −0,351 [−1,466, 0,752]. Không suy ra bộ lọc không nhãn có thể tái tạo mức tăng này.
