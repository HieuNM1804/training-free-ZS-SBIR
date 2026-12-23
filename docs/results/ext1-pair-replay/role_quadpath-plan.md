# Ghép hai chiều từ đầu ra CLIP đến log điểm z

18/12/2026 · research/within-source-tradeoff · 4922e206 · dự kiến Tesla T4, chỉ Ext‑1 phát triển. Nhãn chỉ sau khi chấm z, RGB và mọi bản trùng giữ nguyên. Phân tích trên cache gốc. Không thay phương pháp. Đây là chẩn đoán trên những cặp đóng góp vào cận 2,782, không suy rộng cho mọi truy vấn.

Rút 131.072 cặp photo p,n có hoàn lại theo phần min trong [cận](role_biflip.md), seed 42. Mỗi phía rút độc lập một sketch sai nghiêm theo trọng số nghịch đảo m(m+k) trong cận. Đối chứng ghép cùng p,n với sketch rút đều trong từng lớp, không ép đúng hay sai. Ở mỗi bộ bốn xét hiệu tổng điểm ghép đúng trừ ghép chéo. Trừ hằng riêng của sketch hay photo đều không đổi hiệu này.

So dấu hiệu ghép ở cosine CLS, hiệp phương sai logits theo prior, đáp ứng với chỉ sketch hoặc chỉ photo phi tuyến, và log điểm z. Tách thay đổi dấu giữa prior và cuối theo trung bình hai thứ tự kích hoạt. Kiểm tra log z theo hai cách, tổng trọng số mẫu, mọi đảo nghiêm. Kiểm tra chênh độ chính xác so với rút đều cùng ảnh, cả tỷ lệ đổi đúng thành sai và chiều ngược lại. Báo độ nhạy khi bỏ từng lớp, không dùng percentile bootstrap cho min hai chiều. Không gọi mâu thuẫn chung là bằng chứng thông tin đã mất ở backbone.

Giữ giả thuyết lỗi tập trung ở phép đọc nếu dấu ghép CLS dương trên hơn nửa khối lượng cận và phần này trên 1,5 điểm cả khi bỏ từng lớp. Giữ giả thuyết một phía chi phối nếu hiệu đóng góp mất dấu đúng của hai phía cùng dấu trên toàn bộ 25 lần bỏ lớp, khác cùng ảnh rút đều và qua kiểm soát thứ tự. Nếu không đạt, dùng đối chứng để thu hẹp phát biểu. Không xem khối lượng có thể ghép đúng là mức tăng AP khả thi.
