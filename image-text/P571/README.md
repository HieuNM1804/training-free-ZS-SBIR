# P571 · Độ chắc chắn của sketch

Trong từng lớp chia sketch thành bốn nhóm theo chênh xác suất giữa hai từ dẫn đầu. Q1 có chênh nhỏ nhất. Hạ từ đầu của photo xuống bằng từ thứ hai và chuẩn hóa lại xác suất làm mất 2,11 / 2,45 điểm AP ở Q1 và 0,55 / 0,46 ở Q4. Hiệu Q1 trừ Q4 của mức mất là 1,55 [0,29, 3,04] / 1,99 [0,20, 3,95]. Chênh hai xác suất chưa được hiệu chuẩn thành xác suất dự đoán đúng.

Hậu kiểm P567 trên hai split Sketchy. Lấy trung bình đều theo lớp. CI 95% ghép cụm lớp, 10.000 mẫu, seed 42. Nhãn chỉ để phân tích. [Bảng](effects.csv) · [Mã](report.py).
