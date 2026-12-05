# Cấu hình khóa trước khi chấm TU-Berlin

Trên hai split Sketchy đầy đủ, cùng phương pháp đạt 75,8727 mAP@all và 75,1961 mAP@200. Ba cấu hình được đề cử từ pilot. Hai cấu hình vượt 75 ở cả hai split đầy đủ. Chọn cấu hình đạt trung bình mAP cao hơn trong số đó, `both/zero/joint/null`.

Mỗi ảnh cung cấp một thông điệp patch 768 chiều ở block cuối của OpenAI CLIP ViT-B/32. Gọi `M` là thông điệp sau phép chiếu đầu ra của attention và `P` là ma trận 768 × 512 chiếu biểu diễn thị giác của CLIP. Thay `M` bằng hình chiếu trực giao của nó lên không gian cột của `P`, đồng thời giữ nguyên trạng thái CLS đi vào phép cộng. Hai thông điệp cho cùng 512 tọa độ `M @ P`. Phép thay diễn ra trước MLP cuối, trên cả sketch và photo. Phân bố từ dùng thay đổi logit thực tế do can thiệp. Vector patch dùng để so ảnh và vector truy vấn text B1 giữ nguyên theo công thức đối chứng.

Từ điển gồm 601 danh từ Open Images với một prompt cho mỗi miền. Phần đồng thuận từ dùng B1 ở k = 601 và β = 10. Vector text dùng trong cosine B1 ở k = 601 và β = 30. Chuẩn hóa hình học dùng 4.096 photo seen cố định, giữ nguyên cả dòng trùng byte. Hệ số hiệp phương sai gồm 16 chiều ở mỗi phép đọc thị giác. Mỗi điểm chỉ dùng sketch và photo của cặp đang so cùng các hằng số cố định.

TU-Berlin dùng đủ 2.130 sketch và 27.262 photo, bao gồm 400 dòng photo trùng byte. Chương trình dùng trực tiếp evaluator KD-SBIR cho mAP@all và P@100 trên từng truy vấn. Các đối chứng, seed 42, mã băm của hai kết quả Sketchy, checkpoint và mã nguồn đều được khóa trước phép xếp hạng TU. SHA-256 của quyết định là `53b243f50f824b91c44a020d97ea075f1a35effdfc47fd83b6ee3c479d3b0458`. [Quyết định và toàn bộ checksum](decision.json)
