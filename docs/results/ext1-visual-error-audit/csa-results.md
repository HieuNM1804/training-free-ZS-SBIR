# Khi chuyển từ phân đoạn sang truy hồi, giữ moment cứu được điều gì?

**Loại ứng viên ở Sketchy Ext‑1.** Giữ thống kê của từng ảnh khôi phục phần lớn khả năng truy hồi bị mất khi chuyển CSA sang block 11. So với giữ nguyên CLIP ở block 11 và đọc fixed-prefix, kết quả giảm 0,416 mAP với khoảng 95% [−0,907, +0,073]. Không đạt mức 71,39 đã khóa. Không thay nhiệt độ, vị trí hoặc tỷ lệ để cứu kết quả.

## Đối chứng cùng vị trí, cùng đầu đọc

| Ghi attention | Đầu đọc | mAP | P@100 | Đúng nguồn trong top 10 (%) |
|---|---|---:|---:|---:|
| CLIP gốc | CLS 12 | 30,161 | 41,414 | 1,065 |
| CSA tại 12 | CLS 12 | 16,557 | 26,418 | 0,388 |
| CLIP gốc | Fixed-prefix trên 49 patch sau 11 | **69,159** | **76,854** | **3,759** |
| CSA tại 11, tổng | Fixed-prefix | 25,151 | 39,354 | 0,882 |
| CSA tại 11, trung bình | Fixed-prefix | 40,163 | 53,191 | 1,629 |
| CSA tại 11, khớp hai moment trên từng ảnh | Fixed-prefix | 68,743 | 76,325 | 3,597 |

Tất cả đều dùng cosine thị giác của một vector mỗi ảnh, OpenAI CLIP ViT-B/32, 14.179 sketch và 17.100 photo theo thứ tự chuẩn, giữ ảnh trùng. Khi nhiều ảnh đồng điểm với ảnh nguồn, tỷ lệ đúng nguồn dùng kỳ vọng khi phá hòa ngẫu nhiên. Chỉ số này chỉ dùng để phân tích. AP và P@100 dùng evaluator gốc. Phép tính CLS là toàn bộ visual encoder của CLIP. Cần phân biệt CLS với cách chỉ đọc phần thông điệp từ các patch bằng query phụ thuộc ảnh.

[SCLIP](https://arxiv.org/abs/2312.01597) thay đổi attention để xử lý phân đoạn. Hai dòng đầu đo khả năng chuyển *toán tử* theo [mã CSA gốc](https://github.com/wangf3014/SCLIP/blob/main/clip/model.py#L258-L285) sang CLS cho truy hồi. Bốn dòng sau cô lập việc đổi thông điệp ghi vào patch trước đầu đọc cố định. Khoảng cách điểm giữa hai nhóm còn do thay vị trí và cách đọc. Không thể quy riêng cho CSA. Kết quả này không đánh giá chất lượng phân đoạn của SCLIP.

## Tách ảnh hưởng của điều chỉnh

- Tổng hai softmax cho khối lượng mỗi hàng bằng 2. Chia đôi trước phép chiếu đầu ra nâng mAP **15,012** [10,448, 19,937] so với tổng. Vẫn kém đối chứng fixed-prefix 28,996 điểm.
- Ràng buộc trung bình và độ lệch chuẩn theo kênh lấy từ thông điệp QK của **chính ảnh ấy** nâng mAP **28,580** [24,115, 32,754] so với trung bình hai softmax. So với tổng gốc, chênh lệch là +43,593 [39,130, 48,182]. Việc dùng lại hai moment gốc mang lại thông tin mà một hệ số chung không giữ được. Thí nghiệm này chưa tách riêng đóng góp của từng moment.
- So với fixed-prefix zero-data, P@100 giảm 0,529 [−0,895, −0,147] điểm, tỷ lệ tìm lại nguồn giảm 0,162 [−0,382, +0,048] điểm phần trăm. Chênh mAP so với mốc lịch sử dùng 4.096 ảnh seen là −0,646 [−3,689, +2,516] và so với B1 đã sửa là −0,059 [−4,310, +4,933]. Hai mốc đó chỉ dùng sau khi xếp hạng. Không tính điểm ghép.
- Các khoảng được bootstrap ghép cặp theo 25 lớp, 5.000 lượt, seed 42, giữ cách tính trung bình theo truy vấn. Đây là các đối chiếu thăm dò trên tập phát triển, chưa hiệu chỉnh đa kiểm định. Khoảng chứa 0 không chứng minh hai cách tương đương.

**Đánh giá đóng góp.** Phần có thể kiểm chứng là chuyển cách khớp thống kê của [AdaIN](https://arxiv.org/abs/1703.06868) sang hai thông điệp attention của cùng ảnh trước MLP, trong bối cảnh truy hồi hai miền. Kết quả có ích để tìm nguyên nhân làm giảm điểm khi chuyển toán tử. Chưa có bằng chứng rằng đổi cách phân phối không gian theo CSA tốt hơn giữ QK gốc cho SBIR. Hai phép toán cơ sở đã có trong tài liệu. Chưa đủ cơ sở nhận đây là đóng góp chính.

## Tái lập

- [Giả thuyết, phương trình và ngưỡng đã khóa](csa-protocol.md), [trích xuất](../../../experiments/ext1_visual_error_audit/mvp/csa.py), [chấm điểm](../../../experiments/ext1_visual_error_audit/mvp/csa_eval.py), [thống kê](../../../experiments/ext1_visual_error_audit/csa_report.py).
- Nhánh `research/sbir-csa-moments`, mã nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle 2 × Tesla T4. Mã thăm dò chưa commit. Hai bản kê [đối chứng](results/csa-base.json) và [chuyển cơ chế](results/csa-transfer.json) lưu SHA-256 của đầu vào, mã, kế hoạch và kết quả. Giữ cả trường hợp thất bại.
- Kiểm tra bản tính từng head so với phép nhân ma trận gộp batch và head trên lô đầu mỗi miền. Sai số tuyệt đối tối đa sau ràng buộc khoảng 4,55 × 10⁻⁷ cho trung bình và 1,11 × 10⁻⁷ cho độ lệch chuẩn trên toàn tập. Không có kênh phương sai bằng 0 ở thông điệp CSA. Đã đối chiếu CLS với encoder gốc trên lô đầu và fixed-prefix với toàn bộ đặc trưng lưu. AP, P@100, số ảnh đứng trước và số ảnh hòa với nguồn của fixed-prefix trùng từng truy vấn.
- Với cache như [hướng dẫn phục hồi](restore.md), chạy lần lượt hai giai đoạn trên Kaggle. Trong mỗi giai đoạn có thể chạy song song hai vai trò trên hai GPU. Tham số thứ hai của mỗi lệnh là mã nền ở trên. Phân tích cục bộ bằng lệnh cuối sau khi lấy hai cặp JSON và NPZ.

~~~sh
python -m experiments.ext1_visual_error_audit.mvp.csa sketch e04f01ef40504c31c564b8cfdf6853175ac83488
python -m experiments.ext1_visual_error_audit.mvp.csa photo e04f01ef40504c31c564b8cfdf6853175ac83488
python -m experiments.ext1_visual_error_audit.mvp.csa_eval transfer e04f01ef40504c31c564b8cfdf6853175ac83488
python -m experiments.ext1_visual_error_audit.mvp.csa_eval base e04f01ef40504c31c564b8cfdf6853175ac83488
python -m experiments.ext1_visual_error_audit.csa_report
~~~

[Bảng kết quả](csa.csv) · [Chênh lệch và khoảng bootstrap](csa-contrasts.csv) · [Dấu hiệu theo tầng](trajectory.md)
