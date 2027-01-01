# Cùng ID sketch, điều gì quyết định thứ hạng của photo?

[Giao thức e16e1c8a](TABLE_INTERVENTION_PROTOCOL.md) · [Mã c12e897b](patchstudy/table_intervention.py) · [Ext-1](patchstudy/table_intervention_1.json) · [Ext-2](patchstudy/table_intervention_2.json)

**Ở Ext-2, xáo các điểm ngoài đường chéo khi giữ nguyên điểm trùng ID làm mất 16,66 điểm P@200 nhưng chỉ 0,38 điểm mAP@200.** Ở Ext-1 mất 40,09 điểm mAP@all. Phiên bản giữ cả tổng hàng, tổng cột của bảng đồng xuất hiện và đường chéo cũng có ảnh hưởng khác nhau giữa hai chỉ số. Do đó cần báo số ảnh đúng cùng với chất lượng hạng trong nhóm ảnh đúng. Các đối chứng có cấu trúc đạt kết quả gần hoặc hơn cách tra B.

Cùng một ID sketch được chọn theo đường chéo trong mỗi phép so. Dùng CLIP gốc cả hai phía. Năm thứ tự phá hòa, ba lần tráo cột độc lập trong đối chứng tráo. AP và precision nhân 100.

| Quy tắc | Ext-1 mAP@all | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| FP | 69,159 | 76,854 | 64,692 | 61,532 |
| P376 | 76,442 | 82,218 | 75,322 | 73,286 |
| Tra B | 78,484 | 80,342 | 74,576 | 73,914 |
| Chỉ xét bằng ID | 37,653 | 70,429 | 72,903 | 57,057 |
| Giữ đường chéo và biên, entropy cực đại | 39,468 | 70,579 | 72,735 | 57,877 |
| Tráo phần ngoài đường chéo | 38,395 | 71,041 | 74,195 | 57,246 |
| Cosine hai từ | 68,456 | 79,846 | 74,309 | 72,580 |
| Cosine tâm ảnh | 78,176 | 80,424 | 74,914 | 74,792 |
| Từ so với tâm ảnh | 77,553 | 80,121 | 74,865 | 74,600 |
| Tích hai hàng B | 79,489 | 80,441 | 74,497 | 73,816 |
| Đếm từ về nhì | 70,340 | 80,232 | 74,390 | 73,066 |
| Đếm từ trong top 16 | 78,098 | 80,557 | 74,767 | 74,188 |

Chênh mAP của tra B với entropy cực đại +39,02 [31,40, 46,52] / +1,84 [−0,61, 5,61]. So với xáo +40,09 [31,86, 48,22] / +0,38 [−0,66, 1,55]. So với tích hai hàng B, −1,01 [−1,81, −0,37] / +0,08 [−0,83, 1,15]. Với tần suất top 16, +0,39 [−0,26, 1,08] / −0,19 [−0,55, 0,03]. So FP +9,32 [4,42, 14,60] / +9,88 [5,10, 14,54]. Bảng với các liên hệ thực giúp so với đối chứng mất cấu trúc. Chưa có bằng chứng rằng cần lưu đầy đủ xác suất hoặc dùng đúng phép tra theo cột.

Danh sách ở hai nửa chéo và các lượt giữ quy tắc chọn bằng tương quan có trong JSON. Sai số lớn nhất khi cân bằng bảng đồng xuất hiện dưới 2 × 10⁻¹³. Cấu trúc đồng xuất hiện có tiền lệ ở [Image Retrieval with a Visual Thesaurus](https://media.adelaide.edu.au/acvt/Publications/2010/2010-Image%20Retrieval%20with%20a%20Visual%20Thesaurus.pdf). Lợi ích so với xáo chưa đủ để xác nhận tính mới.

Nhánh research/sketch-table-intervention, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị như trước](SHARED_TABLE_RESULTS.md), chạy table_intervention.py. Khoảng ghép theo lớp 10.000 lần seed 42 trên AP trung bình theo sketch. Chưa hiệu chỉnh nhiều phép thử. Chưa dùng TU-Berlin.
