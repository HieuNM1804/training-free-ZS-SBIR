# Xác minh đầu vào của R từ RGB

18/12/2026 · research/patch-tangent-readout tại e04f01ef · Ext‑1 · T4. Dùng toàn bộ pixel đã xác minh trong role_rgb_exact, cùng CLIP, float32 GPU và batch 64. Kiểm tra chính xác từng hệ số value, attention, ma trận và gain mà R sử dụng ở cả hai miền. Không đi qua mã chẩn đoán ảnh cũ, không đổi điểm. Nếu sai khác, dừng để định vị sai số trước khi kết luận.
