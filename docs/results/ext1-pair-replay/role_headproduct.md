# Liên hệ giữa 12 head tại cùng một vị trí có ích cho R

19/12/2026 · `research/head-product-marginals` trên `4922e206` · ViT‑B/32, Kaggle Tesla T4, Ext‑1 phát triển, giữ 14.179 sketch và 17.100 photo. [Kế hoạch](role_headproduct-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_headproduct.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_headproduct_report.py) · [Bảng](role_headproduct.txt).

Từ cùng 49 đóng góp tại block cuối, giữ nguyên trung bình và từng hiệp phương sai con 64 kênh. Chỉ xóa hiệp phương sai giữa head trước khi chiếu, lấy căn có dấu và chuẩn hóa. Khối lượng tại từng patch vẫn do cả 12 head xác định. Đối chứng dùng kỳ vọng của mặt nạ chia kênh ngẫu nhiên, tính trước phi tuyến. Đây không phải trung bình kết quả nhiều lần chia.

| Cách đọc | mAP | mAP@200 | P@100 | Thắng nguồn (%) |
|---|---:|---:|---:|---:|
| R |72,526|78,559|78,078|62,376|
| Giữ block theo head |71,007|77,930|77,408|61,348|
| Kỳ vọng chia ngẫu nhiên |70,980|78,052|77,504|61,489|

**Loại MVP.** Mất 1,519 [0,869, 2,299] mAP và 1,027 [0,771, 1,273] điểm phần trăm phân biệt ảnh nguồn so với R. Thắng R về mAP ở 4/25 lớp và về ảnh nguồn ở 1/25 lớp. Chênh so với ngẫu nhiên +0,027 [−0,542, 0,530] mAP. CI95 ghép 25 lớp, 5.000 lượt seed 42. Sai số dựng lại R trước căn trên lô đầu mỗi miền tối đa 2,23 × 10⁻¹⁶.

Chưa thể kết luận các head tương đương nhau. Can thiệp đồng thời bỏ nhiều liên hệ giữa các kênh và thay đổi năng lượng sau chiếu. Nó cũng không xác định đối tượng hay nền. Kết quả cho thấy việc bỏ sự biến thiên chung có hại, để ngỏ câu hỏi về cách bảo toàn phân bố attention riêng của từng head trong một biểu diễn chung.
