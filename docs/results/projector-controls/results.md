# Đối chứng phép chiếu cuối của CLIP

Toàn bộ unseen của hai split Sketchy, CLIP ViT-B/32 đóng băng, seed 42. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh. Phép đo chạy trên hai T4.

| Phép đọc | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Cosine CLIP gốc | 30.29 / 41.63 | 36.34 / 33.84 |
| Cùng phép chiếu, bản eager | 30.29 / 41.63 | 36.34 / 33.85 |
| IsoCLIP giữ toàn bộ subspace | 30.29 / 41.63 | 36.34 / 33.85 |
| IsoCLIP bỏ 50 hướng ở mỗi đầu phổ | 49.50 / 59.16 | 53.60 / 49.94 |
| IsoCLIP bỏ 100 hướng ở mỗi đầu phổ | 52.90 / 62.96 | 55.87 / 51.94 |
| PCA 256 chiều từ 601 danh từ | 58.40 / 68.86 | 62.06 / 58.47 |

Semantic cùng phiên đạt 75,35 / 77,10 ở Ext-1 và 72,69 / 71,09 ở Ext-2. Các phép chiếu nâng cosine thị giác rõ rệt nhưng vẫn cách Semantic hơn 10 điểm mAP.

IsoCLIP được triển khai theo phương trình 10 với quy ước vector hàng của OpenAI. Với Wv và Wt, phân rã Wv Wt^T = U S V^T rồi dùng U_kept U_kept^T Wv. Giữ toàn bộ U tái tạo cùng phép chiếu gốc trong sai số số học. Hai mức cắt 50 và 100 là lựa chọn thăm dò trên unseen, chưa phải quét toàn bộ các cấu hình của paper. [IsoCLIP, CVPR 2026](https://arxiv.org/abs/2603.19862)

Đối chứng PCA dùng đúng 601 tên Open Images đã duyệt và template photo của baseline. Nó tham khảo việc kiểm tra mức trừu tượng của tác vụ trong Reevaluating the Intra-Modal Misalignment Hypothesis. Đây là đối chứng chuyển sang tài nguyên hiện có. [Preprint 2026](https://arxiv.org/abs/2603.16100)

Các phép thử này chưa tạo ra contribution mới. Kết quả cho thấy sửa phép chiếu có ích cho cosine thuần thị giác, nhưng chưa đủ giải quyết mục tiêu vượt Semantic. [Mã chạy](score.py) · [Điểm từng truy vấn và log](full-results.zip)
