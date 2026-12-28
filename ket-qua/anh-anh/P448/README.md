# P448 · Tên nằm ngoài top 32 ảnh hưởng đến cả danh sách ảnh

Đây là thí nghiệm chẩn đoán có dùng đáp án. Cả nhóm được sửa lẫn lựa chọn từ tốt nhất đều dùng nhãn. Không dùng kết quả này để công nhận đạt goal.

Chọn đúng nhóm chính của P447. Có ít nhất một ảnh sai đồng thời vượt mọi ảnh đúng theo cả bốn cách đọc P376, giảm riêng một từ không thể đảo được lỗi theo kiểm tra P445, tên đúng có trong từ điển và ngoài top 32 của DD. Giữ nguyên mọi photo, dot, từ điển 32.875 từ, beta 90. Tăng một tọa độ j của q lên thêm d = max(q), chia cho 1+d. Đây là một hệ số chung để giữ điểm trong miền của evaluator. Cách chọn tốt nhất trong 32 tối đa hóa AP riêng cho từng sketch. Giữ DD cho mọi truy vấn ngoài nhóm.

|Đối chứng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Sketch trong nhóm|1.463 / 14.179|1.449 / 12.694|
|AP trung bình gốc trong nhóm|15,73|12,65|
|Chọn đều trong 32|15,38|12,48|
|Chọn tốt nhất trong 32|18,58|21,62|
|Tăng tên lớp thật ngoài 32|80,23|90,78|
|Chênh tên thật so với tốt nhất trong 32, CI 95%|+61,65 [52,65, 68,68]|+69,17 [59,90, 76,62]|
|mAP DD toàn tập|76,25|74,53|
|mAP giả định nếu chỉ sửa nhóm bằng từ tốt nhất trong 32|76,55|75,55|
|mAP giả định nếu chỉ sửa nhóm bằng tên thật|82,91|83,45|
|Đóng góp khi biết tên và biết ca cần sửa, CI 95%|+6,66 [4,27, 9,76]|+8,92 [5,45, 12,69]|

Nếu mở rộng sang toàn bộ P442 và được phép chọn giữ nguyên hoặc tăng một từ trong 32, tối đa 76,93 / 77,65. Giới hạn này chỉ áp dụng cho đúng phép tăng với d trên và DD bên ngoài P442. Phát hiện P447 vẫn đứng vững khi xét AP. Chưa có cơ chế tự tìm từ, chọn đúng ca hay bằng chứng quy lỗi cho một tầng CLIP cụ thể.

AP DD khớp từng bit trên 2.187 / 2.662 ca P442. Tên xuất hiện trong top 32 cho AP trùng khi chọn bằng ID ở 156 / 165 ca. Bootstrap ghép cụm lớp 10.000 lần, seed 42. Tái lập bằng launch.py, fetch.py, report.py sau P376, P442, P445, P447. Xem [kế hoạch](plan.md), [bảng chi tiết](results.csv), [kiểm tra](checks.json).

## Phân tích thêm về hạng từ

Phân tích hậu kiểm sau khi xem kết quả chính, dùng depth.py. Trong nhóm chính, 855/1.463 và 897/1.449 tên nằm ngoài top 512 của cả bốn cách đọc P376. Những ca này đóng góp 66,7% và 67,2% mức tăng giả định khi thêm tên thật. Nếu chỉ sửa khi ít nhất một cách đọc xếp tên trong top 512, kể cả biết đáp án ta được 78,47 / 77,45 toàn tập với cùng quy tắc thêm từ. Phép đo chỉ xét nhóm và can thiệp trên. Chưa phân biệt được tín hiệu đã mất ở bộ mã hóa ảnh hay còn tồn tại nhưng yếu khi đối chiếu với từ. Xem [bảng theo hạng](depth.csv).
