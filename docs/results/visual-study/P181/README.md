# P181 · Tín hiệu lớp đúng thay đổi ở cả value và tương quan của value với attention

Lỗi sâu FP của P180, gồm cả các lần đổi bản vẽ không thành công. Thay đổi U trung bình +0,094152. Trong từng head chiếu value theo hướng hậu kiểm của lớp đúng, tách tín hiệu trung bình và tích của độ phân tán value, độ tập trung attention, tương quan giữa hai đại lượng trên 49 patch. Phân chia tương tác theo Shapley trong tích, tách chuẩn hóa đối xứng. Không ghép vị trí giữa sketch. Đơn vị là phần trăm U có dấu.

|Thành phần|Sau hạng 1.000|CI95 ghép lớp|
|---|---:|---:|
|Trung bình trên patch|34,54|[30,51, 38,40]|
|Độ phân tán value|36,58|[33,42, 40,78]|
|Độ tập trung attention|3,80|[1,98, 5,52]|
|Tương quan attention với value|39,43|[36,22, 42,29]|
|Nghịch đảo chuẩn|−14,35|[−16,73, −11,95]|

H3 và H4 đạt. H1, H2 và H5 trượt. Tương quan trừ độ phân tán là 2,85 [−4,09, 8,06]. Chưa có bằng chứng riêng tương quan chi phối. Tổng hai phần đầu 71,12 [66,73, 75,96]. Phân rã phụ thuộc cách gộp hướng theo trọng số lỗi của từng sketch. Không suy ra thay đổi value sẽ tăng mAP. Hướng lớp cần nhãn nên chỉ đo sau khi chấm. Kiểm tra tiếp thay đổi chung và cục bộ từ block 11.

Kaggle offline, 14.179 sketch từng chiếc, 17.100 photo giữ trùng, 2.500 nguồn. Cosine khớp P166, sai lệch tối đa tái dựng U là 6,05e−8. Tái lập audit.py ở image của P166 và check.py tại workspace với tổng P180. [Khóa](plan.md) · [Kết quả](decision.json) · [Đối chiếu](source.json)
