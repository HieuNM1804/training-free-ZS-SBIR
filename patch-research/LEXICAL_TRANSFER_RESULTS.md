# Bao nhiêu lợi ích của gallery chuyển được sang ảnh mới?

[Thiết kế 6c47d839](LEXICAL_TRANSFER_PROTOCOL.md) · [Mã 9be5d6cd](patchstudy/lexical_transfer.py) · [Ext-1](patchstudy/lexical_transfer_1.json) · [Ext-2](patchstudy/lexical_transfer_2.json)

**Ảnh đích mã hóa độc lập vẫn vượt FP +12,89 và +10,39 khi toàn bộ ảnh dùng để lập từ điển bị loại khỏi tập truy hồi.** Trong thí nghiệm này, một nửa gallery cung cấp đúng một danh sách 58 hoặc 63 ID từ ở Ext-1 và 37 hoặc 38 ở Ext-2. Không mang theo hàng xóm, trọng số hay vector ảnh từ nửa đó. Đổi vai hai nửa và chấm lại. Chỉ các hàng ghi gộp và QG mới cần lân cận của ảnh đích. Ở hai cột toàn gallery, chính các photo được truy hồi cũng tham gia lập danh sách. Hai chế độ có độ dài gallery khác nhau.

| Cách mã hóa | Toàn Ext-1 | Toàn Ext-2 | Chéo Ext-1 | Chéo Ext-2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 69,20 | 63,31 |
| P376 | 76,44 | 75,32 | 76,47 | 74,68 |
| QG | 84,05 | 77,65 | 84,44 | 77,62 |
| Q và G, mọi từ | 75,74 | 73,77 | 75,76 | 73,15 |
| Q và G, cắt ở cuối | 77,41 | 75,18 | 75,48 | 71,91 |
| Q và G, từ từng thắng, chuẩn hóa lại | 82,57 | 76,37 | 82,09 | 73,69 |
| Như trên, bình phương phía photo | 81,02 | 75,70 | 81,19 | 73,15 |
| Thay G bằng cách đọc B của P376 | 82,65 | 75,92 | 81,88 | 73,32 |
| Từ phổ biến sau gộp ở nguồn | 82,98 | 75,72 | 82,66 | 71,08 |
| Từ phổ biến trước gộp ở nguồn | 81,32 | 69,71 | 75,79 | 62,06 |
| Từ ngẫu nhiên | 23,37 | 18,78 | 16,69 | 16,70 |
| Gộp ở đích, cắt ở cuối | 83,72 | 77,55 | 82,53 | 74,32 |
| Gộp ở đích, chuẩn hóa trên danh sách trước gộp | 84,57 | 76,97 | 83,95 | 74,23 |
| Gộp ở đích, từ phổ biến sau gộp ở nguồn | 84,71 | 76,52 | 84,09 | 71,57 |

Q là cách đọc sketch bằng CLS tự nhiên chỉ chú ý 49 patch trong attention cuối, giữ phần dư và MLP. G là CLS photo nguyên bản. CLIP ViT-B/32 duy nhất. Ext-1 chấm mAP toàn bộ, Ext-2 mAP@200. Chỉ phần mềm đánh giá dùng nhãn. Không cần biết trước tên hay số lớp. Bảng không tách ảnh hưởng của Q khỏi việc dùng từ.

## Kiểm tra giả thuyết

- Trên toàn gallery, từ từng thắng với photo độc lập hơn FP +13,41 [9,88, 17,10] và +11,68 [7,10, 16,24]. So với P376, chênh +6,13 [3,43, 9,15] và +1,05 [−1,15, 3,28]. So với từ phổ biến sau gộp, chênh −0,42 [−1,09, 0,22] và +0,64 [−0,48, 2,25].
- Trên hai nửa chéo, chênh với FP +12,89 [8,54, 17,28] và +10,39 [4,14, 16,10]. Với P376 là +5,62 [1,98, 9,45] và −0,98 [−6,50, 3,03]. Với QG là −2,35 [−4,14, −0,81] và −3,92 [−9,05, −0,80]. Khoảng Ext-2 còn rộng. Chọn từ theo độ phổ biến sau gộp cho điểm cao hơn ở Ext-1. **Chưa xác lập lợi ích riêng của điều kiện từng thắng.**
- Từ điển của nửa nguồn vẫn chứa từ dẫn đầu của 99,43% / 99,86% photo đích ở Ext-1, 99,41% / 98,58% ở Ext-2. Dù độ phủ cao, so với QG, chỉ cắt ở cuối đã mất trung bình 3,30 điểm ở Ext-2. Cần kiểm tra ảnh hưởng của từ bị bỏ lên sketch và lên từng nhóm photo. Độ phủ tính trên photo không trực tiếp đo AP của sketch.

## Tái lập và giới hạn

Nhánh research/sketch-lexical-transfer. [Chuẩn bị cache](WORD_GEOMETRY_RESULTS.md), chạy lexical_transfer.py như [census](CENSUS_RESULTS.md), trên A100-SXM4-40GB qua training-free.ipynb. Lô 512 truy vấn độc lập. Với sketch, dùng softmax đủ rồi giữ tọa độ trong S tương đương xếp hạng bằng softmax trên S trong số học chính xác. Với photo tính lại softmax trên S trừ các hàng cắt ở cuối và các mốc đủ từ. Tách photo và phá hòa với seed 42. Khoảng 95% bootstrap theo lớp trên chênh lệch từng sketch, 10.000 lượt. Các khoảng không bao gồm thay đổi do chia lại photo hay nhiều phép thử. Ảnh phát hiện và ảnh đích rời nhau theo chỉ mục, cùng phân bố lớp. Chưa kiểm tra trùng ảnh gần giống. Hai split dùng phát triển, chưa chấm TU-Berlin.
