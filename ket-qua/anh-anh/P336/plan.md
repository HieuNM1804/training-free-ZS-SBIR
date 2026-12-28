# P336 · Chỉ đổi độ lớn logit có tái tạo sai lệch của P334?

Dùng 40 sketch mỗi lớp như P334 và toàn bộ photo DD. Đo cùng hướng trước và sau chuẩn hóa, đồng thời áp chính xác hệ số chuẩn hóa này lên logit DD ban đầu. Dự đoán đổi riêng thang đo tái tạo trên nửa tổn thất AP trên cả hai split, CI cặp theo lớp dương, seed 42. Báo AP với bộ chấm gốc và AP trước ánh xạ để khoanh vùng ảnh hưởng làm tròn. Không dùng kết quả trước ánh xạ làm benchmark. Không tuning.
