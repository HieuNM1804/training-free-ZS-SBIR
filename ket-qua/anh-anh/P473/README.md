# P473 · Hướng tương tác trung bình của 231 cặp

**Loại.** Với từng sketch, trừ dự đoán cộng đã chuẩn hóa khỏi kết quả thật mỗi cặp, lấy trung bình rồi chiếu lên tiếp diện tại DD. Cộng hướng này vào DD, chuẩn hóa lại và đọc trên cùng từ điển. Không đổi bất kỳ photo hay cách chấm nào. Mẫu seed 42, 40 sketch/lớp. CI ghép lớp 10.000 lượt.

|Đại lượng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Tương tác|75,525|72,646|
|Chênh và CI 95%|−0,898 [−1,478, −0,317]|−1,862 [−2,858, −0,799]|
|Đảo hướng|75,046|73,333|
|Tên vào / ra 32|12 / 39|10 / 33|
|Vào từ sau 512|0|1|

Cosine trung vị giữa hướng tương tác và hướng cộng tiếp tuyến là −0,782 / −0,803. Đây có thể là hiệu ứng triệt tiêu hình học. Không dùng nó làm bằng chứng CLIP có cơ chế ức chế ngữ nghĩa. DD khớp từng AP P350. Dùng P472, chạy `python -B run.py launch`, `python -B run.py check` rồi `python -B report.py`. [Bảng](scores.csv) và [đối chứng](vs.csv).
