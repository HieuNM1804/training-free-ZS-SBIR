# P138 · Đối chứng thay photo trong cùng cặp lớp

Khi ghép lại cùng cặp lớp sau chấm, hiệu ứng vẫn còn phần lớn. Ở FP, tương tác giữa lỗi cũ và mới là 2,475 khi giữ nguyên hai photo, 2,107 khi giữ ảnh thứ nhất, 2,094 khi giữ ảnh thứ hai và 1,788 nếu đổi cả hai. Thay bằng lấy mẫu có hoàn lại nên vẫn có thể gặp lại cùng ảnh.

Tương phản giữ hai − giữ ảnh thứ nhất − giữ ảnh thứ hai + đổi cả hai là 0,061 [0,015, 0,116]. So với NP tăng 0,059 [0,026, 0,090]. Cả hai qua điều kiện đặt trước nhưng hiệu ứng nhỏ. Chưa quy lỗi cho một phép tính cụ thể trong encoder. P139 thử phép cộng các head. Các số đo là điểm khối lượng lỗi, không phải chênh lệch mAP.

Lượt đầu lỗi trục NumPy trước khi tạo kết quả. Lượt sửa dùng take trên trục cuối và giữ nguyên kế hoạch. check.py xác minh lại với số liệu P137 cho cả CLIP → NP và CLIP → FP từng cặp lớp và nửa mẫu. Dùng lock-b.json cho lượt đúng. 10.000 bootstrap hai đầu seed 42. Khoảng tin cậy có điều kiện trên mẫu Ext‑1.
