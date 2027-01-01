# Cùng hiệp phương sai, lệch hơn 40 điểm mAP

[Thiết kế và đẳng thức](WORD_GEOMETRY_PROTOCOL.md) · [Mã](patchstudy/word_precise.py) · [Ext-1](patchstudy/word_precise_1.json) · [Ext-2](patchstudy/word_precise_2.json)

**Giữ toàn bộ trung bình và hiệp phương sai của logit từ vẫn có thể làm giảm mạnh kết quả.** Với mỗi bộ token trộn, mọi cặp ảnh vẫn có cùng tương quan Pearson giữa hai vector logit trước softmax như ở P376. Trên hai split Sketchy đã dùng để phát triển, mức giảm trung bình trên ba phép trộn là 51,33 [46,14, 56,72] và 43,66 [37,08, 50,24] điểm. Đây là kết quả chẩn đoán. Phép trộn làm thay đổi cả phân bố biên lẫn quan hệ giữa các giá trị cực đại. Chưa thể quy toàn bộ chênh lệch cho ngữ nghĩa từng từ.

| Quy tắc, không dùng lân cận | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| CLIP gốc | 30,16 | 36,18 |
| FP | 69,16 | 64,69 |
| Hai vector ảnh đầu vào của P376, cosine trực tiếp | 53,41 | 59,13 |
| P376, 32.875 token thật | 76,44 | 75,32 |
| Đảo dấu từ sau trừ tâm | 16,22 | 21,08 |
| Trộn trực giao giữ trung bình và hiệp phương sai, trung bình ba seed | 25,12 | 31,66 |
| Hạng song tuyến tương ứng với Gaussian | 37,62 | 52,97 |
| Log điểm gốc trừ hạng song tuyến | 74,74 | 74,04 |
| Thành phần chẵn theo dấu của log điểm | 70,31 | 71,97 |
| Thành phần lẻ theo dấu của log điểm | 64,97 | 67,46 |

Khoảng ghép của P376 trừ đối chứng Gaussian là +38,82 [32,27, 45,58] và +22,35 [15,25, 29,71]. Hạng song tuyến yếu khi dùng riêng, nhưng khi bỏ nó khỏi log điểm P376 vẫn mất 1,70 [0,55, 2,84] và 1,28 [0,10, 2,52] điểm. Không có tính cộng tuyến trên AP. Không dùng P376 đã có làm phương pháp mới. Phép tiếp theo cần phân biệt ảnh hưởng của phân bố logit mỗi ảnh và việc hai ảnh cùng có điểm cao trên đúng tọa độ từ.

## Kiểm tra và tái lập

Nhánh research/sketch-word-geometry, Colab NVIDIA A100-SXM4-40GB trong training-free.ipynb. Dùng [gallery_fp, ce_tokens và ce_native](CONDITIONAL_RESULTS.md), sau đó chạy ce_language và word_precise với quy ước log như trước. Mã tạo từ và Q, B như [đợt P376](COUNTEREVIDENCE.md). Hai nhánh encoder lấy từ cùng checkpoint ViT-B/32. Không cần tên lớp hay sketch khác lúc truy hồi. Hai split phát triển, không dùng TU-Berlin.

Giao thức be7ea821. Bản float32 4b941c12 dừng ở Ext-2 do lỗi kiểm tra log trên 12 × 12 cặp, 0,00010924 vượt 0,0001. Chạy lại cả hai split với 7e58dcb5, dùng float64 cho bảng từ, phân bố, tích vô hướng dài 32.875 và kiểm tra đẳng thức. Sai khác tối đa trên mẫu dưới 9 × 10⁻¹⁵. Sai số Frobenius tương đối của hiệp phương sai ở ba phép trộn dưới 1,5 × 10⁻¹⁵. Các vector ảnh từ mã hóa gốc vẫn là float32. Mỗi lần so 512 truy vấn độc lập với toàn gallery. GPU xếp ổn định, P376 khớp báo cáo trước dưới 0,001 mAP. Các khoảng 95% dùng 10.000 bootstrap ghép theo lớp seed 42, chưa hiệu chỉnh nhiều phép so.
