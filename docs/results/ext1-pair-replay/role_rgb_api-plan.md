# Tái lập trực tiếp từ RGB

18/12/2026 · research/patch-tangent-readout · e04f01ef · T4 · Ext‑1. Chạy riêng R và z từ RGB, chỉ dùng nhãn trong evaluator sau khi tính điểm. Đối chiếu AP từng sketch với bản đã lưu, yêu cầu sai khác mAP dưới 0,001 điểm. So một ảnh chạy riêng và trong batch ở mỗi miền và kiểm tra khi thay thứ tự batch. Không sửa pixel hay gộp các lần chạy. Không dùng pipeline chẩn đoán để trích đặc trưng.
