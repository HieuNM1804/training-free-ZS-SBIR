# Từ tỷ lệ thắng sang mAP đầy đủ

22/12/2026 · research/causal-name-state · 4922e206. Kiểm tra [phân rã cặp](role_expcontrast.md) trên 14.179 sketch và 17.100 photo Ext‑1. Giữ hai từ điển riêng. So cosine logit trừ trung bình L, chuyển sang cosine mũ phía sketch Q hoặc photo G hoặc cả hai E, rồi bỏ chuẩn L2 thành tích vô hướng T. Kiểm tra E−L và T−E ở @all và @200 theo CI95 ghép 25 lớp, 5.000 lần seed 42. B1 chuẩn và Z chuẩn giữ nguyên. B1 dùng ánh xạ sketch gốc, photo CLIP khi kiểm tra L,Q,G,E,T. Đây là chẩn đoán, không tính gain method. Không tuning.
