# P864 · Phân biệt giả thuyết và bằng chứng chung trên từ điển đầy đủ

P862–863 cho thấy lợi ích của một prompt có thể đổi dấu ở lớp cạnh tranh. Phép trừ đọc đều 49 patch làm mất cả nghĩa. Kiểm tra trên mọi token xem một sketch rút hai giả thuyết độc lập theo q có đủ bằng chứng để dùng ảnh phân biệt bên nào thắng. Không dùng tên lớp hay nhãn để lập cặp.

Với q của sketch natural49, p của photo DD, β 90, hᵢ = qᵢ Σⱼ qⱼ sign(qᵢ − qⱼ). Giả thuyết chính là hᵀp, chênh kỳ vọng bằng nửa xác suất photo ủng hộ bên thắng trừ bên thua. Chia h cho chuẩn L1 để giữ độ chính xác. Hai rút trùng hoặc ngang xác suất cho hiệu 0. Đây là phép kiểm tra diễn giải đối đầu, liên hệ binary tournament selection và mean difference, chưa nhận mới. P558 so hai từ đồng thời, P574 tích lũy theo thứ hạng, P863 trừ thành phần thị giác.

Đối chứng bỏ dấu âm dùng phần dương của h. Phân phối bên thắng và bên thua giữ xác suất chung để kiểm tra độ sắc. Đối chứng hoán đổi hai token đầu và san đều chúng, giữ nguyên tổng. Nếu thứ tự hai từ quan trọng, hoán đổi phải tệ hơn san đều. Không dùng các cột để chọn hệ số. Chỉ giữ cơ chế chính nếu hơn DD và P376 từ 1,5 điểm ở cả hai mẫu với cận dưới CI dương.

Mẫu P630, 40 sketch/lớp, đủ photo cả bản trùng. Không đọc ảnh tham chiếu D cho thuật toán. KD-SBIR, bootstrap ghép cụm lớp 10.000 seed 42. Kiểm tra trùng DD và P376 trên mẫu. Không mở TU.
