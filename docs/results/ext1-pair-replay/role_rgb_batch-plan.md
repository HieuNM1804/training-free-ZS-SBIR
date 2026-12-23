# Tách sai số theo kích thước batch khi chiếu CLS qua text

18/12/2026 · research/patch-tangent-readout · e04f01ef · T4 · Ext‑1. Đã thấy 28 AP khác rất nhỏ khi chạy z từ RGB. Giữ đúng CLS và ngân hàng text, chỉ đổi số hàng trong tích ma trận và softmax từ 512 sang 64. Nếu 64 tái lập toàn bộ kết quả từ RGB, 512 tái lập kết quả tham chiếu và mọi khác biệt tập trung ở các truy vấn đó, thay đổi kích thước phép tính đủ giải thích sai khác ghi nhận. Không can thiệp vào kết quả, không chọn batch theo điểm.
