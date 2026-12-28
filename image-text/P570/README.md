# P570 · Độ nhạy với mốc cắt và mẫu số

Dùng lại điểm từng cặp của [P568](../P568/README.md) và [P569](../P569/README.md). Tính độ nhạy tương đối của phía ứng viên bằng trung bình hai chênh lệch AP khi hạ từ dẫn đầu phía truy vấn so với phía ứng viên, lấy đều theo lớp ở hai chiều. Chỉ phân tích sau chấm. Không thay evaluator chính thức.

| Thay đổi độ nhạy, điểm AP | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Chỉ giữ hạng 1–200, giữ tổng số ảnh đúng R làm mẫu số | +0,466 | +0,404 |
| Đổi R thành số ảnh đúng trong top 200 | +0,882 | +0,817 |
| Tổng | +1,348 | +1,221 |

Đây là một thứ tự phân rã cụ thể. Khi thay mẫu số cố định min(200,R) bằng số ảnh đúng tìm được, chênh lệch chỉ −0,188 [−0,571, 0,179] / +0,085 [−0,232, 0,398]. Chưa thể quy hiệu ứng cho riêng việc mẫu số phụ thuộc truy vấn. Khoảng tin cậy 95% ghép theo lớp, 10.000 lượt, seed 42.

Chạy report.py với các tệp terms của P568–P570 để tái lập [bảng](effects.csv). Đối chứng đo độ nhạy của một can thiệp trên DD. Các số trong bảng không phải mức tăng của một phương pháp mới.
