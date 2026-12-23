# Độ nhạy với vị trí lưới patch

Toàn bộ unseen của hai split Sketchy được chấm trên hai T4, frozen CLIP ViT-B/32 và seed 42. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh.

| Điều kiện | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic có ảnh gốc và lật ngang | 75,35 / 77,10 | 72,69 / 71,09 |
| Ảnh gốc | 74,59 / 76,09 | 71,58 / 70,08 |
| Dịch tròn ngang 16 pixel | 74,59 / 76,05 | 71,53 / 70,09 |
| Dịch tròn ngang 32 pixel | 74,20 / 75,65 | 71,43 / 69,95 |
| Trung bình xác suất gốc và dịch ±16 pixel | 75,80 / 77,56 | 73,05 / 71,62 |

Dịch 16 pixel làm đổi tên đứng đầu ở 33,91% / 36,66% sketch và 20,54% / 16,15% photo. Dịch 32 pixel làm đổi tên ở 16,05% / 15,70% sketch và 10,65% / 8,61% photo. Đây là độ nhạy dự đoán, chưa xác định liệu tên đổi là đúng hay sai. Phép dịch tròn có thể tạo đường nối hoặc cắt vật thể ở mép ảnh.

Đối chứng bổ sung ghép mỗi sketch với photo cùng lớp có khoảng cách hai logits đứng đầu gần nhất, trước khi quan sát kết quả dịch ảnh. Dùng cùng ngân hàng drawing cho hai miền và chỉ giữ cặp lệch margin không quá 0,1. Có 14.158/14.179 và 12.654/12.694 sketch đủ điều kiện. Với dịch +16 pixel, tỷ lệ đổi tên của sketch và photo ghép cặp là 33,96% và 30,63% ở Ext-1, cùng 36,63% và 30,33% ở Ext-2. Chênh lệch nhỏ hơn đáng kể so với phép so sánh thô. Dùng cùng ngân hàng photo cũng cho chênh lệch còn 1,67 và 6,43 điểm phần trăm.

Kết quả này thu hẹp kết luận về độ nhạy theo miền. Một phần lớn khác biệt thô liên quan đến độ mơ hồ của dự đoán gốc. Phần chênh lệch sau ghép cặp chưa xác lập nguyên nhân nhân quả và chưa chứng minh lỗi aliasing cụ thể. Phép ghép dùng nhãn lớp thật cho mục đích chẩn đoán, có dùng lại một photo cho nhiều sketch, và caliper 0,1 là lựa chọn thăm dò. [Mã chẩn đoán](confidence_audit.py) · [Ext-1](confidence-sketchy_1.json) · [Ext-2](confidence-sketchy_2.json)

Đối chứng dịch một patch cùng mã vị trí giữ cosine đầu ra trên 0,9999 ở batch đầu của mỗi shard. Trung bình ba pha tăng 0,45 / 0,36 điểm mAP so với Semantic có lật ngang, với ba lượt đọc sketch so với hai. Các ngân sách này khác nhau và mức tăng chưa đạt mục tiêu nghiên cứu.

Prior art PPOM đã xử lý pha lưới patch bằng trung bình dự đoán của CLIP qua các dịch chuyển nửa patch. PPOM dùng reflection padding và các nhóm dịch ngang, dọc, chéo trên ViT-B/16 với prompt-learning hosts. Pilot hiện tại dùng circular shifts ngang trên ViT-B/32. Các khác biệt triển khai này chưa đủ để tuyên bố novelty. Giữ nhánh ở chẩn đoán. [PPOM, preprint 2026](https://arxiv.org/abs/2608.13969) · [Shift-equivariant ViTs, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Rojas-Gomez_Making_Vision_Transformers_Truly_Shift-Equivariant_CVPR_2024_paper.html)

[Giao thức](protocol.md) · [Mã encode](encode.py) · [Mã chấm](score.py) · [Điểm từng truy vấn và log](full-results.zip)
