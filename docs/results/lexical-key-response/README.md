# Đổi vùng đọc từ, giữ nguyên vector CLIP trung bình

[Đáp ứng theo key của từng sketch](../query-key-dependence/README.md) giúp tăng mAP thị giác. Khi chuyển đáp ứng đó sang phép đọc từ, mAP kết hợp trên hai mẫu thử **giảm 0,015 / 0,196 điểm**. Kết quả thứ hai có khoảng 95% nằm hoàn toàn phía âm. Dừng trước TU.

## Giả thuyết và cơ chế

Giữ nguyên B1, phép đọc V của [bộ lọc cố định](../static-patch-read/README.md), hiệp phương sai và photo. Đo tác dụng của việc đổi xác suất một vùng được dùng làm bằng chứng cho từ ở sketch. Gọi aᵢ là trọng số của patch i theo độ lớn đóng góp vào đầu ra CLIP, αₕᵢ là attention gốc từ CLS tới i, tính cả tự chú ý CLS trong mẫu số. Dùng quy ước mỗi head giải thích một phần của aᵢ theo tỉ lệ αₕᵢ. Đây là giả định, vì các đầu ra head có thể triệt tiêu nhau. Xác suất chung ban đầu là Jₕᵢ = aᵢ αₕᵢ / ∑ₗαₗᵢ.

Gọi d = (K − K̄)(q₀ − q̄)/8 theo từng head. K là key của chính sketch đã trừ trung bình theo vị trí. K̄ và q̄ là trung bình key và query của 4.096 photo seen không nhãn. q₀ được tạo từ CLS đầu vào. d là thay đổi log tỉ số vị trí do hướng chung sau khi trừ thay đổi dự đoán từ key trung bình. Phần này vẫn có thể mang thông tin chung của miền.

Ở mỗi head, đổi điều kiện theo vị trí bằng J′ₕᵢ ∝ Jₕᵢ exp(dₕᵢ), chuẩn hóa lại để tổng của head bằng ∑ᵢJₕᵢ. Đây là nghiệm tường minh tối thiểu hóa KL(J′ || J) − ⟨J′,d⟩ dưới ràng buộc đó. Trừ giá trị tối ưu khỏi hàm mục tiêu tại bảng khả thi bất kỳ được đúng KL của bảng đó so với J′. Không có bước gradient hay hệ số điều chỉnh mới.

Đặt a′ᵢ = ∑ₕJ′ₕᵢ. Dùng vᵢ là vector value đã chiếu và chuẩn hóa của patch, u là embedding CLIP gốc, D là tổng độ dài đóng góp. Đọc tại i bằng u + D(vᵢ − ∑ⱼ a′ⱼvⱼ). Trung bình theo a′ cho đúng u, nên cả 601 logit trung bình vẫn giữ nguyên. Sau đó dùng a′ trong [phép đối chiếu từng patch](../local-lexical-agreement/README.md). Thay đổi xác suất từ sau softmax và lấy căn vẫn có thể xảy ra dù logit trung bình không đổi.

## Kết quả

| Thay đổi duy nhất ở đường từ sketch | mAP Ext-1 / Ext-2 | Số lần trượt |
|---|---:|---:|
| Giữ nguyên | 77,124 / 76,355 | 58 / 35 |
| d theo key riêng, giữ tổng mỗi head và trung bình | 77,109 / 76,159 | 59 / 34 |
| Chỉ bản đồ chung K̄(q₀ − q̄)/8 | 77,049 / 76,308 | 59 / 31 |
| Tổng d và bản đồ chung | 77,045 / 76,146 | 58 / 33 |
| Thay đổi logit đầy đủ K(q₀ − q)/8 | 77,048 / 76,151 | 59 / 35 |
| Hoán vị vị trí d | 76,944 / 76,220 | 60 / 34 |
| Đảo dấu d | 77,114 / 76,405 | 56 / 31 |
| Đổi trọng số nhưng giữ tâm cũ | 77,257 / 76,249 | 58 / 35 |
| Chỉ đổi tâm, giữ trọng số cũ | 76,940 / 76,192 | 58 / 32 |
| Cho tổng từng head thay đổi | 77,097 / 76,163 | 59 / 34 |

Khoảng cách biến phân toàn phần trung bình của trọng số vị trí là 0,113 / 0,110. Với phân bố từ, khoảng cách còn 0,057 / 0,050 và từ đầu thay đổi 5,75 / 4,46% số sketch. Chênh lệch mAP của đề xuất so với gốc là −0,015 [−0,147, 0,101] / −0,196 [−0,365, −0,035]. Phương án này sửa 2 / 1 ca trượt và làm mất 3 / 0 ca trúng. Tổng ca trượt không tăng nhưng mAP trung bình không vượt bản gốc hay bản đồ chung. Không lấy đối chứng đảo dấu làm kết quả chính.

[TraceCLIP](https://arxiv.org/abs/2607.26107) đã dùng đường ghi từ patch sang CLS để lấy thông tin cục bộ. [Is CLIP Cross-Eyed?](https://arxiv.org/pdf/2604.05971) phân bổ lại attention khi bỏ tự chú ý. Phép thử riêng ở đây thay trọng số của bằng chứng từ theo tỉ số vị trí có điều kiện, giữ hai đại lượng bất biến. Lợi ích trên đường thị giác không đủ để chuyển thành lợi ích cho ngôn ngữ.

Hai T4 Kaggle, seed 42, CLIP ViT-B/32 đóng băng, 800 / 672 sketch, giữ mọi dòng của 17.100 / 12.552 photo. Ext-1 dùng mAP@all và P@100, Ext-2 dùng mAP@200 và P@200. Khoảng ghép cặp lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh nhiều phép thử. Không thay đổi k, β, prompt hay ảnh gốc.

[Mã](../../../tf_sbir/lexical_key_response.py) · [Tiêu chí đặt trước](../../../experiments/lexical_key_response/study.py) · [Ext-1](results/support-pilot-sketchy_1.json) · [Ext-2](results/support-pilot-sketchy_2.json) · [Xác minh](../../../experiments/lexical_key_response/verify.py)

```powershell
python -m pytest -q tests/test_lexical_key_response.py
python -m experiments.lexical_key_response.verify
```
