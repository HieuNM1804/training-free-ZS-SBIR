# Kết quả ba phép thử độc lập trên Sketchy Ext‑1

**Quyết định ngày 15/12/2026. Loại cả ba theo ngưỡng đã khóa.** Hướng 1 tốt nhất, có cải thiện nhỏ so với baseline cùng điều kiện. Chưa đạt mức tăng đủ để giữ. Không điều chỉnh trọng số, thêm thành phần hoặc chạy tổ hợp sau khi xem kết quả.

Mỗi lượt dùng 14.179 sketch, 17.100 photo, 25 lớp, 242.460.900 cặp. Giữ thứ tự gốc và mọi photo trùng. Không huấn luyện, không từ điển, không TTA, không thống kê gallery khi trích xuất. Mỗi descriptor phụ thuộc duy nhất vào ảnh đầu vào và CLIP ViT-B/32 đóng băng. Chỉ dùng Ext‑1 để phát triển. Không có kết quả trên tập kiểm tra độc lập cho các giả thuyết này.

| Phương pháp | mAP | P@100 | Δ mAP so với 69,159 [95%] | Δ so với 69,389 [95%] | Số lớp cải thiện so với zero-data |
|---|---:|---:|---:|---:|---:|
| Chỉ mục gốc chuẩn hóa trên 4.096 photo seen | 69,389 | 77,848 | | | |
| Fixed-prefix 49 patch zero-data | 69,159 | 76,854 | | | |
| 1. Giới hạn độ phủ ở sketch | **69,989** | **77,483** | **+0,830 [+0,433, +1,258]** | +0,600 [−2,286, +3,742] | 20/25 |
| 2. Chiếu trực giao theo độ chi tiết của photo | 65,436 | 75,423 | −3,723 [−5,346, −2,278] | −3,953 [−7,289, −0,536] | 3/25 |
| 3. Cosine giữa hai trường đóng góp cục bộ | 53,165 | 74,287 | −15,994 [−19,207, −12,587] | −16,225 [−20,226, −11,951] | 1/25 |

Chênh lệch dùng cùng truy vấn, bootstrap theo lớp 5.000 lần, seed 42. Mỗi lần bốc lại 25 lớp có hoàn lại, giữ gallery cố định, tính trung bình AP của toàn bộ truy vấn trong mẫu. Tỷ lệ lượt bootstrap có chênh lệch ít nhất +2,00 so với chỉ mục gốc lần lượt là 18,14%, 0,04% và 0%. Đó là thống kê của mẫu phát triển, không phải xác suất thành công trên tập mới.

## Điều rút ra

1. Giới hạn độ phủ tác động 13.347/14.179 sketch. Số ô attention hiệu dụng trung bình giảm từ 17,51 xuống 11,98. Khối lượng attention di chuyển trung bình là 15,85%. Kết quả phù hợp với nhận định cách phân bổ không gian có ảnh hưởng đến truy vấn. Chênh lệch −6,38 AP quan sát ở những cặp bản vẽ khác nhau đã đánh giá quá cao mức lợi ích có thể kỳ vọng từ một phép can thiệp. Không đủ bằng chứng rằng xác định độ phủ bằng nét tốt hơn việc tăng độ tập trung một cách chung.
2. Trục hiệp phương sai của độ chi tiết chiếm trung bình 36,10% độ dài vector khi chiếu. Giữ nguyên một ảnh phẳng có trục bằng 0. Đã kiểm tra trực giao ở mọi ảnh còn lại. Loại thành phần này làm giảm mAP. Không có cơ sở coi toàn bộ thành phần là nhiễu miền.
3. Phép đối sánh cục bộ giữ lại tổng các vector gốc nhưng làm mAP giảm mạnh hơn mức giảm P@100. Sai số cực đại khi khôi phục vector bằng tích phân dưới $2,54\times 10^{-7}$. Đã kiểm tra cosine của mỗi trường với chính nó, tính đối xứng và so sánh với tích phân trực tiếp float64 trên cả hai GPU. Ràng buộc trùng vị trí trong khung tọa độ attention quá bất lợi trong phép thử này. Chưa tách riêng ảnh hưởng của tư thế, góc nhìn và kích thước.

Không phương pháp nào đạt 71,39. Theo [quy tắc đã định](proposals.md), không chạy đối chứng cơ chế dành cho phương pháp qua ngưỡng. Không tuyên bố bằng chứng về novelty đủ cho một bài báo hoặc kết quả tổng thể 75.

## Tái lập

Từ thư mục gốc của nhánh, đọc kết quả đã lưu với NumPy trên CPU.

~~~powershell
python -m experiments.ext1_visual_error_audit.mvp.gate coverage detail fields
python -m experiments.ext1_visual_error_audit.depth_report
~~~

Dữ liệu số và SHA-256 nằm trong [results](results). File mvp-*.npz lưu AP và P@100 từng query, thứ tự gallery và chẩn đoán của từng hướng. Đây là bảng chỉ số. Ảnh và cache embedding không nằm trong Git.

Trên phiên Kaggle đã có cache từ [Bước 1](README.md), chạy module [freeze](../../../experiments/ext1_visual_error_audit/mvp/freeze.py) cho mỗi đối số sketch và photo. Đầu ra gốc trên 31.279 ảnh khớp chính xác trước khi áp dụng can thiệp. Các module [coverage](../../../experiments/ext1_visual_error_audit/mvp/coverage.py), [detail](../../../experiments/ext1_visual_error_audit/mvp/detail.py), [fields](../../../experiments/ext1_visual_error_audit/mvp/fields.py) nhận mã commit tương ứng làm đối số duy nhất. Tệp kết quả nằm trong results ở gốc phiên, cần sao chép cạnh báo cáo để chạy lại [bộ kiểm tra](../../../experiments/ext1_visual_error_audit/mvp/gate.py) trên CPU. Xem [phân tích riêng tín hiệu ở block 11](depth.md).
