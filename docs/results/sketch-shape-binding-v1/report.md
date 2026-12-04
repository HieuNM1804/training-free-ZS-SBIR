# Đưa tỷ lệ ngang–dọc của sketch vào query text

Phương pháp giữ tám danh từ và trọng số của baseline β = 30. Nó đo độ trải ngang và dọc của nét vẽ, rồi dùng chênh lệch embedding giữa hai mô tả “wide silhouette” và “tall silhouette” của danh từ đứng đầu. Sau khi trừ chênh lệch chung của từ “object”, chỉ thành phần ngoài không gian tám embedding danh từ được thêm vào query. Điểm retrieval là cosine trực tiếp với embedding RGB gốc.

| Split | Query | Gallery | mAP (%) | Δ mAP (điểm) | Precision (%) | Giao thức |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sketchy-Ext-1 | 14,179 | 17,100 | 66.608 | -0.044 | 70.957 | mAP@all, P@100 |
| Sketchy-Ext-2 | 12,694 | 12,552 | 68.417 | -0.026 | 66.758 | mAP@200, P@200 |
| TU-Berlin-Ext | 2,130 | 27,262 | 68.058 | -0.008 | 72.754 | mAP@all, P@100 |

Các lượt chấm trên Kaggle tái lập chính xác mAP và precision của baseline trên cả ba split. Hai đối chứng dùng dấu đảo ngược và mô tả vật thể chung có cùng góc dịch chuyển với phương pháp trên từng query. Khoảng tin cậy bootstrap theo lớp và các ablation được lưu trong JSON của mỗi split. Các split unseen đã từng được khảo sát. [Sketchy-Ext-1](sketchy_1.json) · [Sketchy-Ext-2](sketchy_2.json) · [TU-Berlin-Ext](tuberlin.json)

## Thông tin mất ở bước chuyển sang text

Sau khi so trong cùng lớp và cùng danh từ dự đoán, tương quan giữa tỷ lệ ngang–dọc đo từ nét và độ ưu tiên của CLIP cho hai mô tả là **0.527 / 0.571 / 0.486** với embedding sketch gốc và **0.245 / 0.293 / 0.276** với query text baseline. Phép đo dùng prompt sketch ở nhánh sketch và prompt photo ở nhánh đích. Đây là tương quan của hai phép đọc ở hai miền. Khi trả tín hiệu hình dạng lại theo cơ chế đã thử, mô tả đúng có mAP thấp hơn mô tả đảo trên cả ba split. Kể cả được dùng nhãn để chọn bản tốt nhất giữa baseline và hai dấu ở từng query, mức tăng tối đa chỉ là **0.102 / 0.143 / 0.161 điểm** ở độ lớn đã khóa. [Đối chiếu per-query](validation.json)

## Dư địa ở bước chọn từ

Trên mỗi sketch, chọn thứ hạng tốt hơn giữa baseline và tám thứ hạng tạo từ từng từ đơn cho dư địa **10.98 / 16.57 / 10.50 điểm mAP**. Mở quyền chọn sang toàn bộ 601 từ cho thêm **17.00 / 14.37 / 12.60 điểm**. Đây là phép chọn có nhãn với gallery đầy đủ. Có 304 cặp danh từ–lớp được chấm lại bằng KD-SBIR, cho AP và precision trùng với bảng tra đã lưu. [Chẩn đoán theo danh từ và lớp](diagnosis.json)

Khi dùng chính tỷ lệ ngang–dọc để ưu tiên các từ trong top‑8, tỷ lệ đồng thuận với từ có AP cao hơn, cân theo chênh AP và lấy trung bình theo lớp, là **48.14 / 46.25 / 45.13%**. Dữ liệu bác bỏ việc dùng riêng dấu hiệu này để chọn danh từ tốt hơn. Phép đo kế tiếp cần kiểm tra thông tin phân biệt giữa các từ trong chính biểu diễn sketch của CLIP. [Chẩn đoán chọn từ](naming.json)

Mã đã khóa trước lượt chấm ở commit `8c7aa6b`. Các phép chẩn đoán chọn từ dùng nhãn sau inference. [Giao thức](../../../experiments/sketch_shape_binding/protocol.md) · [Mã của query](../../../experiments/sketch_shape_binding/shape_query.py) · [Đối chứng chọn từ](../../../experiments/sketch_shape_binding/noun_selection_diagnosis.md)
