# P253 · Ảnh hưởng của Route khi thay từ điển duy nhất

Khóa trước. Giữ từng ảnh và đường đọc như P243, thay một nguồn công khai duy nhất là 601 tên Open Images boxable. Lý do là các từ dự đoán sai ở P236 thường có cả hàng xóm ủng hộ. Cần biết thay tập ứng viên bằng các khái niệm vật thể có giải quyết được không. Dự đoán tăng so với 20.931 ở nhóm trượt tên thuộc từ điển 601 nhưng giảm nếu tên vắng. Không quy nguyên nhân cho kích thước vì khác cả nội dung. Chạy toàn bộ để so đúng từng sketch, đối chiếu P241 và P243 bằng ghép cụm lớp. Giữ nguyên prompt drawing of a, photo of the và Dot 90. Đối chứng nguồn từ điển, không phải B1 gốc, không tuyên bố novelty, không trộn nguồn. Phải kiểm tra cặp CLS và Route cho cả hai phía, nguyên ảnh, giữ các bản trùng. Không dùng TU.

| Split | Phép đọc | mAP | Chênh | CI 95% |
|---|---|---:|---:|---:|
| 1 | CLIP | 30.161 | +0.000 | [+0.000, +0.000] |
| 1 | native_native | 74.518 | +0.206 | [-6.027, +5.353] |
| 1 | Route_native | 73.729 | -1.977 | [-8.032, +2.992] |
| 1 | native_Route | 74.659 | -0.413 | [-6.499, +4.493] |
| 1 | Route_Route | 73.963 | -2.506 | [-8.339, +2.088] |
| 1 | 01_Route | 69.576 | -1.336 | [-7.206, +3.553] |
| 2 | CLIP | 36.176 | +0.000 | [+0.000, +0.000] |
| 2 | native_native | 72.056 | -0.815 | [-6.543, +4.381] |
| 2 | Route_native | 69.066 | -3.267 | [-8.029, +0.871] |
| 2 | native_Route | 70.506 | -3.839 | [-10.095, +1.722] |
| 2 | Route_Route | 67.965 | -5.493 | [-10.406, -1.522] |
| 2 | 01_Route | 61.808 | -7.031 | [-12.514, -1.913] |

Ext-1 dùng AP toàn gallery. Ext-2 dùng AP@200. Tất cả photo giữ trùng. Bootstrap 10.000 lần ghép theo lớp. Không phải đánh giá độc lập.
Chênh so với cùng cách đọc ở P241. Xem factorial.csv để tách tương tác và hindsight.csv cho cận hậu nghiệm có dùng nhãn.
