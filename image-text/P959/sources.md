# Đối chiếu tài liệu cho P947–960 · 30/12/2026

Đọc theo câu hỏi về phần bằng chứng được giữ lại trong sketch. Các từ khóa đối chiếu gồm geometric loss, target block overlap, attention head decomposition, source retrieval, competing words. Chưa xác lập ưu tiên công bố.

* [CLIPasso, v2](https://arxiv.org/abs/2202.05822v2), phụ lục C và E.1–2. So sánh riêng nhận dạng lớp và instance, sự phụ thuộc của chi tiết vào tầng dùng cho mất mát hình học và trọng số ngữ nghĩa. Hạn chế ở hình nền phức tạp được nêu ở trang 12. P953 nhận ra nguồn khá tốt nhưng thất bại ở phân biệt lớp khi khống chế điểm. Vì thế tách hai kiểm tra và thêm P956–958. Không kế thừa tối ưu nét hay tạo ảnh.
* [I-JEPA, v3](https://arxiv.org/abs/2301.08243v3), hình 3, mục 3 và 9, bảng 7. Dự đoán biểu diễn vùng mục tiêu bằng ngữ cảnh quan sát với predictor đã học. P930–946 đã kiểm tra tách vị trí, còn P954 tái dùng sketch khi chọn từ nên không đủ điều kiện gọi là dự đoán độc lập. Đối chứng điều kiện không phải bằng chứng hình học mới.
* [Gandelsman và cộng sự, v4](https://arxiv.org/abs/2310.05916v4), mục 3, phương trình 5 và mục 4. Kế thừa duy nhất việc tách tổng đóng góp attention theo head và token. Mỗi thông điệp có thể đã chứa ngữ cảnh toàn ảnh. Không diễn giải Mᵢ là chỉ có thông tin từ ô i. P952b dùng thông điệp cuối của F49 và chiếu tuyến tính, không phân rã toàn bộ CLIP. P955 kiểm soát hệ số attention, chuẩn và thành phần khớp F49.

Các phép kẹp điểm P931b và xác suất F49/N49 lấy từ repo. P195 đã nêu khó khăn về ảnh nguồn, P377 đã kiểm tra mẫu số, P850 đổi điểm cắt, P681 đã xét cạnh tranh cục bộ và P787–788 đã xét từ trội. Phần riêng của P956–960 là chẩn đoán giới hạn di chuyển ảnh ở P376 với hai cutoff và đối chứng kẹp theo cùng hit, chưa phải một phương pháp mới.
