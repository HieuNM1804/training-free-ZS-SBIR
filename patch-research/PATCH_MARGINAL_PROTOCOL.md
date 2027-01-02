# Patch tốt khi đứng riêng có giúp cả nhóm?

Từ một lượt mã hóa ảnh gốc, dùng [loại cạnh attention](https://aclanthology.org/P19-1282/) ở đầu đọc FP. Với từng patch, trừ đóng góp của nó và chia cho tổng trọng số còn lại theo head. Không thay pixel. Giữ photo FP.

Trên 49 vị trí, so AP của patch đứng riêng với ΔAP khi thêm nó vào 48 patch khác. Đo độ đồng thuận thứ tự, tỷ lệ đóng góp dương ở patch tốt nhất và cận bỏ một patch có nhãn. Xét riêng 12 patch gần FP. Chấm FP, bỏ patch nhận nhiều nhất và ít nhất, bỏ patch gần FP nhất. Nếu mức tăng tối đa dưới +5, dừng hướng bỏ một patch. Bootstrap lớp, seed 42.
