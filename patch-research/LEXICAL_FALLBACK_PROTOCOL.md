# Có thể xác định điểm chuyển giữa hai từ điển từ chính một sketch?

[Giữ cố định ảnh đúng](SAME_POSITIVE_RESULTS.md) cho thấy ảnh có FP cao bị giảm điểm tương đối sau khi chỉ giữ 1.363 từ. [Một tên ngoài C](OPTIONAL_NAMES_RESULTS.md) làm tốt hơn ở các ảnh đúng sâu nhưng chưa giữ được hạng đầu. Cần kiểm tra trực tiếp xem hiệu ứng đó có phụ thuộc vào độ mạnh quan sát được của chính cặp hay không.

Với phân bố sketch q, photo p của P376, gọi K = q·p, H = q·q, U là phần của K trong C và b là khối lượng p trong C. H là xác suất hai mẫu độc lập rút từ q cho cùng kết quả. Đây là thang điểm riêng cho mỗi truy vấn, không phải xác suất nhận dạng đúng đã hiệu chuẩn. Trong cùng một truy vấn K/H có thứ tự giống K. Việc chia cho H chỉ có thể giúp xác định mức chuyển giữa nhiều truy vấn.

**Giả thuyết**. Ở nơi một photo khớp thông qua cả từ điển tốt ít nhất bằng sketch tự khớp, giữ nguyên K. Khi bằng chứng yếu, quy về cách chấm U/b. Kiểm tra một cách chuyển liên tục bằng trọng số K/(K+H) cho K, phần còn lại cho U/b. Công thức
$$s = (K^2 + H U/b)/(K+H)$$
là trung bình theo hai mức bằng chứng cạnh tranh với cùng đơn vị xác suất. Đây là mô hình kiểm định, không suy ra tính tối ưu. Với U/b cố định, đạo hàm hình thức theo K có thể âm nếu U/b quá lớn, nên đếm tỷ lệ vi phạm và không dùng kết quả sai đơn điệu để khẳng định thiết kế an toàn. Không dùng gradient để tính điểm.

Đối chứng K, U/b, FP, trung bình 1/2, đảo chiều trọng số, mốc đều 1/N, mốc tự khớp photo p·p, chuyển cứng tại K=H. So tỷ lệ cặp có K≥H và trọng số trung bình cho nhóm 100 ảnh đúng có FP cao, phần còn lại, ảnh sai. Đo AUC trên từng sketch so K (trung bình trong truy vấn phải khớp), và độ cân bằng hai nhóm khi dùng ngưỡng cố định 1/N. Kiểm tra trước dự đoán có cải thiện precision trong nhóm 100 hit đầu so với C và trong phần còn lại so với P376. Đo mAP, P@K, trắng, hạng đầu, bootstrap 10.000 lần ghép lớp seed 42. Chỉ theo đuổi nếu hơn P376 trên cả hai split, thắng trung bình đều và mốc không điều kiện, có lợi thế cụ thể của H. Đây là chẩn đoán về điểm chuyển còn thiếu, phép nội suy đơn thuần không đủ tính mới. Không dùng TU.
