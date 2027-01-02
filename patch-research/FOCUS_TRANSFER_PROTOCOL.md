# Độ trải attention có dự báo AP khi giữ nguyên các nét?

## Điểm quyết định

[Ưu tiên từ bằng thuộc tính giác quan](SENSORY_WORDS_RESULTS.md) thua đối chứng cùng bộ trọng số. [Dùng FP chọn giữa gốc và tô](FILL_BALANCE_RESULTS.md) có trần dưới 5 điểm trên Ext-1. [Lỗi chỉ sketch sai và cả ba đúng](ERROR_TRIAD_RESULTS.md) đều còn nhiều. Nếu nhiều khác biệt bắt nguồn từ cách đọc một hình, cần phân biệt chỉ báo độ khó với thông tin có thể khai thác trên chính hình đó.

[Điều tra ngày 15/12](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/d1c724f3/docs/results/ext1-visual-error-audit/README.md) báo ở Ext-1 FP, bản có attention trải rộng hơn so với lượng nét có AP thấp hơn 4,89 điểm trong cặp cùng nguồn. Khi giữ số ô phẳng và độ phủ nét gần bằng nhau, bản có attention rộng hơn kém 5,36. Tuy nhiên [ép độ phủ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/d1c724f3/docs/results/ext1-visual-error-audit/mvp.md) chỉ tăng 0,83. [Độ nhạy khi lật](MIRROR_RELIABILITY_RESULTS.md) đã thất bại khi dùng để chọn giữa FP và P376. Lần này cố định cách tính điểm, so hai hướng của chính hình. Không ghép thêm tín hiệu hay áp đặt ngưỡng tối ưu.

## Hai so sánh

Dùng cùng lượng cạnh mỗi ô của đợt 15/12. Tại mỗi pixel lấy tổng trị tuyệt đối sai phân phải và dưới, ngoài mép coi là 0, lấy trung bình trong ô 32 × 32. Gọi E là nghịch đảo tổng bình phương của phân bố sau chuẩn hóa. Nếu toàn ảnh không có cạnh dùng đều. M đo tương tự trên trung bình attention đã chuẩn hóa của 12 head cuối trên 49 patch, dùng query CLS khởi tạo với FP và query tự nhiên với Q của P376. Không tính chính CLS. F là khối lượng attention ở các ô phẳng theo định nghĩa trên.

1. Sau khi chấm độc lập, ghép mọi cặp bản vẽ cùng photo nguồn để tái hiện mức chênh AP theo chiều tăng M−E, cũng đo riêng M, E và F. Bổ sung tập cùng số ô phẳng và |ΔE| ≤ 1. Đo thêm điều kiện này kèm tỷ lệ tổng lượng cạnh lớn trên nhỏ ≤ 1,1. Tính trung bình trong từng nguồn rồi trung bình đều nguồn. Kích thước nhóm thay đổi do ghép. Đây là phân tích hậu kiểm, không dùng sketch khác để tạo hay chọn kết quả.
2. Với từng sketch cố định, đọc bản gốc và lật ngang. Tính E và tập ô phẳng một lần ở bản gốc rồi lật đúng bản đồ này để tránh đổi quy ước pixel tại biên. Giữ nguyên E, tổng lượng cạnh và số ô phẳng của cặp. Dự đoán bản có M thấp hơn có AP cao hơn. Báo chênh AP theo chiều tăng M, tỷ lệ thắng, đối chứng F và trường hợp M cùng chiều hoặc ngược chiều F. Dùng tỷ lệ thắng cân bằng hai thứ tự AP, hòa dự đoán tính nửa, bỏ hòa AP khi tính tỷ lệ. Lật cũng làm đổi hướng vật thể và cách CLIP đọc, không diễn giải thành quan hệ nhân quả của attention.

Định lượng hiệu ứng nếu chọn M thấp hơn cho từng sketch, so với chọn đều, trung bình điểm, bản gốc và trần chọn bằng AP thật. Hòa dùng bản gốc. Không dùng đáp án để suy luận. Dừng nếu tương quan trên các bản vẽ khác người không chuyển sang so sánh trong một hình, hoặc chọn theo M không hơn trung bình điểm với cả hai split. Không coi phép chọn bằng độ trải có tính mới độc lập. Không tiếp tục tối ưu phép lật kể cả nếu có dấu hiệu.

Chạy training-free.ipynb, đủ hai gallery, giữ ảnh trùng, KD-SBIR, mAP chính, P@K, trắng trong top 200, hạng đúng đầu. Kiểm định pixel khi thay ứng viên và sketch khác. Ghép cặp bootstrap lớp 10.000 lần seed 42. Không dùng TU-Berlin.
