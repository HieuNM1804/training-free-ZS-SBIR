# Một hướng chung có chỉ tạo ưu tiên vị trí cố định?

[Phép phân rã trước](../contrast-query-constraint/README.md) cho thấy phần lớn mức tăng mAP thị giác khi đổi query của sketch có thể quy cho cùng một vector dịch m trên mọi ảnh. Trên hai pilot, **bản đồ cố định và đáp ứng của key riêng từng sketch với m cùng giúp tăng mAP thị giác**. Bằng chứng về phân biệt giữa các ảnh trong cùng lớp yếu hơn.

## Tách tương tác trong không gian logit

Trong mỗi head, lấy q cuối và q₀ cố định sau phép chiếu Q. Từ cùng 4.096 photo seen không nhãn, lấy trung bình q̄ và trung bình K̄ của 49 key tại từng vị trí. Các ma trận key đều đã trừ trung bình trên lưới. Đặt m = q₀ − q̄, e = q̄ − q và X = K − K̄. Ta có

```text
K(q₀ − q) / 8 = (K̄m + Xm + K̄e + Xe) / 8.
```

Lần lượt cộng từng tập con trong bốn hạng này vào Kq/8, dùng softmax trên 49 patch rồi đọc V. Thay đổi ở phía sketch. Giữ nguyên photo, B1, xác suất từ, hiệp phương sai và chuẩn hóa của [bản bộ lọc cố định](../static-patch-read/README.md). Mỗi ảnh vẫn có 49 vị trí gốc. Đây là 16 lượt xếp hạng riêng. Chẩn đoán hậu kiểm dùng trung bình trên 24 thứ tự thêm thành phần để chia đúng mức thay đổi tổng. Các ma trận Gram lưu lại có cả tích chéo. Bốn thành phần có thể tương quan với nhau.

| Thành phần trong thay đổi logit | Đóng góp mAP thị giác Ext-1, khoảng 95% | Ext-2, khoảng 95% | Đóng góp mAP kết hợp Ext-1 / Ext-2 |
|---|---:|---:|---:|
| K̄m, cùng một bản đồ | +0,677 [0,192, 1,159] | +1,156 [0,442, 1,970] | +0,128 / +0,089 |
| Xm, đáp ứng riêng theo key | +0,967 [0,284, 1,667] | +1,338 [0,285, 2,551] | +0,115 / +0,232 |
| K̄e, đáp ứng riêng theo query | −0,075 [−0,199, 0,043] | −0,166 [−0,407, 0,053] | −0,045 / −0,040 |
| Xe, tương tác phần dư | +0,139 [−0,178, 0,474] | +0,175 [−0,308, 0,757] | +0,032 / +0,031 |
| Tổng | +1,708 [0,682, 2,734] | +2,502 [0,767, 4,842] | +0,230 / +0,312 |

Dùng riêng K̄m đưa mAP thị giác từ 68,011 / 65,952 lên 68,830 / 67,252. Dùng riêng Xm đạt 69,066 / 67,404. Thêm cả hai đạt 69,617 / 68,391. So với K̄m, đóng góp của Xm lớn hơn 0,289 [−0,336, 0,933] / 0,182 [−0,691, 1,045]. Cả hai khoảng chứa 0. Độ lệch key so với trung bình photo seen vẫn có thể chứa ưu tiên vị trí chung của sketch và các khác biệt khác giữa hai miền. Không thể diễn giải Xm là nội dung thuần túy.

Với K̄e, mAP kết hợp giảm 0,045 [0,0003, 0,103] / 0,040 [0,002, 0,081] điểm, trong khi tỉ lệ thắng một photo cùng lớp trên đường thị giác tăng 0,104 [0,036, 0,172] / 0,110 [0,004, 0,227] điểm phần trăm. Giữ riêng trung bình key rồi thay query có thể tạo hai tác động trái chiều. Không chọn cách xếp hạng mới theo dấu của một hàng.

## Giới hạn

[Is CLIP Cross-Eyed?](https://arxiv.org/pdf/2604.05971) nhận diện ưu tiên tâm và phân bổ lại attention khi bỏ tự chú ý của CLS. [ResCLIP](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_ResCLIP_Residual_Attention_for_Training-free_Dense_Vision-language_Inference_CVPR_2025_paper.pdf) thay đổi cách kết hợp attention cho dự đoán theo vùng. Ở đây luôn điều kiện trên 49 patch tại cùng block và tách hai nguồn biến thiên với mốc độc lập. Cần kiểm tra tiếp tác dụng của Xm trên đường đọc từ vì tác dụng của Xm trên V chưa đảm bảo đổi thứ hạng có ích khi thêm xác suất trùng từ.

CLIP ViT-B/32, hai T4 Kaggle, không huấn luyện hay gradient, seed 42. Pilot 800 / 672 sketch, gallery chính thức 17.100 / 12.552 photo, kể cả mọi bản trùng. Ext-1 mAP@all, Ext-2 mAP@200. Lấy mẫu lại 5.000 lần theo lớp, khoảng 95% ghép cặp chưa điều chỉnh nhiều phép thử. Không chấm TU hay dò tham số.

[Phép tách](../../../tf_sbir/query_key_dependence.py) · [Kế hoạch](../../../experiments/query_key_dependence/study.py) · [Ext-1](results/interactions-pilot-sketchy_1.json) · [Ext-2](results/interactions-pilot-sketchy_2.json) · [Kiểm tra](../../../experiments/query_key_dependence/verify.py)

```powershell
python -m pytest -q tests/test_query_key_dependence.py
python -m experiments.query_key_dependence.verify
```
