# P313 · Không xóa nhầm từ đúng quan trọng đến đâu?

Phân tích dùng nhãn. Giữ lượng xác suất xóa và từ mạnh nhất trong cụm sai như P311. Cách thứ nhất xóa ngẫu nhiên phần còn lại từ các hạng sau. Cách thứ hai áp dụng cùng thứ tự ngẫu nhiên nhưng bỏ qua các từ có lớp dẫn đầu là lớp đúng của sketch. Cách thứ ba xóa chính xác cả cụm sai. Dùng một nửa ảnh để gán lớp theo AP và nửa kia để đo, sau đó đổi vai. Xem protected.csv và decomposition.csv.

| Phép chẩn đoán | Ext‑1 | Ext‑2 |
|---|---:|---:|
| DD nửa gallery | 76,278 | 73,972 |
| Đối chứng cùng lượng và từ mạnh nhất | 76,467 | 75,091 |
| Thêm bảo vệ từ dẫn về lớp đúng | 77,922 | 78,868 |
| Xóa đúng cụm sai | 78,320 | 79,553 |

Bảo vệ tăng 1,455 [1,046, 1,884] và 3,776 [2,343, 5,764], dương trên 25/25 và 21/21 lớp. Nhắm đúng cụm còn tăng 0,398 [0,273, 0,538] và 0,686 [0,513, 0,876]. Hai thành phần phụ thuộc thứ tự đối chứng. Tỷ lệ 78,5% và 84,6% tính trên chênh lệch giữa xóa cả cụm và đối chứng cùng lượng, không phải tỷ lệ lỗi CLIP hay phần tăng so với DD. Khác biệt giữa đối chứng bảo vệ và xóa cụm chỉ thay thế 0,88% / 1,05% xác suất toàn từ điển, nên không suy rộng thành ngưỡng trên của phương pháp mới. Kết quả theo nhóm thiếu tên ở Ext‑2 chỉ có ba lớp. Kiểm tra chéo P311 xác nhận cùng y, group, mass, lớp và điểm loại cụm.
