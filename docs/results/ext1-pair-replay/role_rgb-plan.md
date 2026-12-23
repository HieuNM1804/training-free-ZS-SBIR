# Kiểm toán đầu vào trên Sketchy Ext‑1

18/12/2026 · research/patch-tangent-readout tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4. Kiểm tra toàn bộ ảnh trong manifest Ext‑1 từ Kaggle với từng bản lưu. Đòi cùng byte, cùng tensor đầu vào theo normal_transform(224) của KD-SBIR và sai số tuyệt đối lớn nhất dưới 1e-5 ở cả CLS và fixed-prefix. Chỉ dùng RGB, resize bilinear và chuẩn hóa CLIP. Nếu sai, tạm dừng diễn giải các kết quả phụ thuộc cache, xác định điểm khác trước khi chấm tiếp. Không dùng đường tính edge của chẩn đoán cũ. Không thêm view vào retrieval.
