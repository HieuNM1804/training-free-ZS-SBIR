# Kiểm tra độ chính xác của so sánh ảnh nguồn

18/12/2026 · research/redraw-angular-innovation · e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle T4 · Ext‑1. [Phép đo cũ](role_preference.md) dùng 0,5(1+s) trong float32 và trung bình theo nguồn. [Đo mới](role_crossangle.md) dùng s gốc, trung bình theo sketch. Tách ảnh hưởng của làm tròn và đơn vị trung bình bằng bảng 2×2 trên z, kiểm tra trường hợp hòa và thay đổi lựa chọn cả hai sketch trong một cặp nguồn. Xác minh khớp 25 lớp trước khi diễn giải. Dùng cùng điểm của ảnh RGB. Phép kiểm không thay đổi đầu đọc hay evaluator.
