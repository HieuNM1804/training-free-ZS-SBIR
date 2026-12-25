# P188 · Chênh lệch biên theo tầng trên cặp bản vẽ đã khóa

Khóa 2026-12-25T22:13:20.917624. Hậu kiểm P144, P186 Ext‑1. Giữ 10.490 cặp khác AP ít nhất 30 điểm sau khi bỏ đóng góp ảnh nguồn của Psham, trung bình đều trong nguồn rồi theo nguồn. Lặp với CLIP gốc chọn cặp để kiểm tra độ nhạy. Dùng FP đọc B9, A10, B10, A11, B11. C là biên trung bình ảnh đúng khác nguồn trừ ảnh sai. I là điểm ảnh nguồn trừ các ảnh đúng còn lại. D là hiệu bản cao trừ thấp. Phép đo cùng thay hai phía, chưa quy cho sketch.

H1 D(C) tăng qua MLP10, H2 tăng qua MLP11, H3 tổng tăng hai MLP hơn nửa D(C) ở FP. H4 mức tăng D(C) qua hai MLP lớn hơn tăng D(I). H5 H1–H4 giữ khi chọn bằng CLIP. CI95 ghép 25 lớp 10.000 lượt seed 42. Nếu H3 hoặc H5 trượt bỏ cách giải thích hai MLP chi phối. Không dùng chọn cặp khi truy hồi. Không tính thêm hạng hay sửa điểm.
