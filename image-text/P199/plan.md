# P199 · Cân bằng đóng góp của các head ảnh và chữ

Khóa 2026-12-26T02:03:07.043434 Ext‑1. P181 thấy độ phân tán value đóng góp 36,58% mức tăng biên khi đổi bản vẽ ở lỗi sâu FP. P194 đổi hướng của value và key cho hiệu khác nhau ngay cả khi khớp góc. P198 sửa key làm hỏng thêm 21,65 triệu cặp ròng. Giả thuyết mới là FP khuếch đại hướng mà nhiều head thị giác dễ ghi, nhưng head chữ khó ghi. Có thể do giá trị riêng của ảnh, không cần chữ.

Dùng tín hiệu biến thiên đi từ từng head ở block cuối qua VO và phép chiếu có gộp hệ số LN. Cho hai Gram độc lập A và B, giải XAX=B trên nón PSD. Cả hai ảnh dùng căn X trên FP, một vector và cosine. Không prompt, từ điển hay cutoff. So với bỏ chữ bằng B=I, tráo tọa độ B, chỉ dùng projector, chung một tín hiệu cho các head, IsoCLIP 150/50 nguyên bản và trên FP. Tách sketch và photo. Tất cả từ một checkpoint. Không thay ngưỡng sau chấm.

Giữ khi tăng ≥2 điểm so với Psham và vượt mọi đối chứng hai phía, CI95 ghép lớp có cận dưới dương, tăng ít nhất 17 lớp so Psham. Cặp sửa vượt hỏng sau hạng 1000 của FP, số ảnh đúng vào vượt ra top 200 so FP và Psham. Hiệu chỉnh có thể hại vị trí đầu khi ảnh cần dấu hiệu không thể diễn đạt bằng chữ. Thất bại thì loại. Kiểm tra score sau căn ID chính xác và báo riêng sai khác native KD. Chỉ chẩn đoán khi lệch. Seed 42.
