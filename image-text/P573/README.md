# P573 · Tác động của từ dẫn đầu photo

Giữ nguyên các cặp trùng từ đầu. Trong phần còn lại, phân biệt cặp mà DD cho điểm cao hơn sau khi hạ từ đầu photo và cặp có quan hệ ngược lại. Đặt S = qᵀp, j là từ đầu photo và g là chênh hai xác suất đầu photo. Khi hạ từ j rồi chuẩn hóa, S − S_mới = g(qⱼ − S)/(1−g). Một từ không đứng đầu sketch vẫn nâng điểm nếu qⱼ > S. Lấy trung bình đóng góp biên ở hai thứ tự can thiệp trên AP. Chênh mức mất giữa Q1 và Q4 do các cặp được nâng điểm là 1,37 [0,21, 2,75] / 1,93 [0,15, 3,88]. Phần do cặp bị hạ điểm là 0,09 / 0,04, cả hai CI chứa 0. Quy mô các nhóm cặp chênh nhau. Chưa chứng minh khuếch đại phần này sẽ tăng mAP.

Hậu kiểm P567 trên hai split Sketchy. Lấy trung bình đều theo lớp. CI 95% ghép cụm lớp, 10.000 mẫu, seed 42. Nhãn chỉ để phân tích. [Bảng](effects.csv) · [Mã](report.py).
