# Có đáng phát triển bộ chọn phía?

Hậu kiểm [kết quả](RECIPROCAL_RESULTS.md), giữ nguyên thuật toán và gallery. Kiểm tra khớp cả 5 chỉ số của từng hàng. Chỉ sau khi chấm, dùng nhãn chọn AP cao nhất giữa FP, đóng góp sketch và đóng góp photo cho mỗi truy vấn. Đo lại với cả hai mức cắt để tách ảnh hưởng của metric.

Đếm riêng số truy vấn trắng top 200 được cứu, mới mất, phần giao hai phía và thay đổi số ảnh đúng. Ngừng phát triển bộ chọn giữa ba bảng nếu cận thấp hơn +5 ở một split. Không suy rộng sang mọi cách dùng patch.
