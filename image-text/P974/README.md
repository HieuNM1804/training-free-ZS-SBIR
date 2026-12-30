# P974 · Độ sâu của ứng viên đầu tiên có ích trên hai nửa gallery

Từ có ích ở đây nghĩa là dùng riêng xác suất của từ đó trong photo đạt ≥50 AP trên cả hai nửa được chấm theo P948c. Đây là phép đo có nhãn, không phải điểm truy hồi. Tất cả 25 / 21 lớp đều có từ đạt tiêu chí, dao động 29–696 / 121–982 từ. Không khẳng định các từ đó là tên đúng. Ở nhóm P972 dưới 50 AP trong cả 18 cấu hình, trung vị thứ hạng DD là 51 / 39. Trong 135 / 104 trường hợp, 53 / 45 có từ đầu tiên ở 1–32, 64 / 59 ở 33–512, còn 18 / 0 nằm sâu hơn. P376 lần lượt là 57 / 52, 60 / 52 và 18 / 0. Ở top 512 phải so với độ phủ ngẫu nhiên cao 81,48% / 97,14% do số cơ hội.

Sau P948c, chạy transfer.py abd630 p974c launch, fetch.py p974c và report974.py. P974 lệch AP khi đổi lô. P974b trùng biến. P974c giữ lô gốc và tính lặp toàn bảng, sai số tối đa 1,79e−7, không thay trạng thái. Thời gian 103,27 / 34,85 giây T4. Cụm lớp 10.000 lượt seed 42. [Kế hoạch](plan.md) · [Kiểm tra](plan974b.md) · [Bảng](effects974.csv).
