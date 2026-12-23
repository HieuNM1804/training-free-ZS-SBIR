# Các head cần cùng vị trí hay cùng độ ưu tiên?

19/12/2026 · `research/shared-competition-readout` trên `4922e206` · Ext‑1 phát triển, Kaggle T4. Phép bác bỏ cách giải thích sau [thử nghiệm đã loại](role_jointhead.md). Không thêm mô-đun, không chọn hay tinh chỉnh cách ghép theo điểm thu được.

Với mỗi head, sắp xếp đồng thời value và xác suất theo attention giảm dần, hòa giữ thứ tự vị trí ban đầu. Dùng cùng công thức kỳ vọng Gumbel-max nhưng nay biến ưu tiên được chia sẻ ở cùng thứ tự attention. Đây là thay đổi quan hệ giữa các biến ẩn. Không đổi tọa độ ảnh, token trong ViT hay phân bố riêng từng head. Trung bình và mọi moment đơn head phải giữ nguyên. Kiểm tra tính bất biến của trường hợp độc lập trên lô đầu. Đo xác suất các head chọn trùng vị trí thực và trùng thứ tự ở cả hai cách ghép và độc lập, trung bình đều 66 cặp head mỗi ảnh. Báo tỷ lệ hòa.

Nếu ghép theo độ ưu tiên cho hiệu tương tự ghép vị trí thì không quy mức tăng cho cùng vùng ảnh. Để giữ giải thích theo vị trí, cần ghép vị trí hơn ghép thứ tự trên mAP và thắng ảnh nguồn qua CI95 ghép theo lớp, 5.000 lượt seed 42. So áp lực đồng bộ bằng xác suất trùng chỉ số. Không suy ra đây là tác dụng của hình dạng hay tiền cảnh. Không chấm TU hay Ext‑2.
