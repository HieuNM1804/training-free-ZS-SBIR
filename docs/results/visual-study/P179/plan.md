# P179 · Khi cùng ảnh nguồn được vẽ khác đi, biên giữa hai lớp phục hồi từ đâu?

Khóa 2026-12-25T20:36:51.425103. Hậu kiểm Ext‑1 trên bảng cosine P166. Giữ nguyên mẫu, trọng số và hai seed P167. Với lỗi p đúng lớp A xếp sau n sai lớp B, xét bản vẽ cùng nguồn làm đảo cặp nghiêm ngặt. Từ q lỗi tới q’ đúng, tính thay đổi trung bình cosine của A bỏ p, B bỏ n, và C là trung bình đều 23 lớp còn lại. Gọi U=ΔA−ΔC, V=ΔC−ΔB. Phần còn lại L=Δbiên−U−V là hiệu ứng riêng của hai ID. Đo thêm tỷ lệ thay đổi cùng dấu trên nửa gallery chẵn và lẻ theo ID trong lớp. Không dùng nhãn trong suy luận hay xếp lại ảnh.

H1 ở lỗi FP sau hạng 1.000 U>V. H2 U lớn hơn nửa Δbiên. H3 U dương đồng thời ở cả hai nửa trên hơn 75% trọng số lỗi được sửa. H4 U>V ở Psham. CI95 ghép 25 lớp, 10.000 lần seed 42. Nếu H1 hoặc H2 trượt, bỏ cách giải thích chủ yếu do mất lớp đúng. Hậu kiểm sau chọn lỗi, chưa định danh nguyên nhân encoder. Không suy ra kết quả ngoài Ext‑1.
