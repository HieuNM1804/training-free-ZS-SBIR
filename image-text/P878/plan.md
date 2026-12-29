# P878 · Từ được cùng head hỗ trợ trên hai miền?

P877 cho thấy tích chéo head làm mất 29,01 / 24,98 điểm mAP khi chỉ so ảnh hưởng của việc trả lại khối lượng patch. Kiểm tra trên biểu diễn đầy đủ. Hai phía N49, drawing, 32.875 từ, β90 như P867. Tách biệt khỏi DD và P376 làm mốc. Không chọn từ hay head. Mỗi ảnh được xử lý độc lập.

Gọi q là phân bố của N49 đầy đủ. H là head được hoàn lại gM từ trạng thái cut với prior đều, p_h là phân bố từ khi hoàn đúng một head. Xác suất hậu nghiệm r(h|w) = p_h(w)/∑_a p_a(w). Mỗi từ có vector 12 chiều φ(w,h) = q(w) sqrt(r(h|w)). Điểm duy nhất là tích vô hướng toàn bộ φ. Chuẩn của từng khối bằng q(w). Điểm tối đa bằng dot gốc khi hai posterior trùng. Đây là hệ số Bhattacharyya trong từng từ, cơ chế cần kiểm tra là quy trách nhiệm cho head qua can thiệp. Không tuyên bố mới cho kernel. Không cộng điểm. Không huấn luyện.

Đối chứng N49×N49 không phân biệt head. Âm xoay vòng head photo một vị trí, giữ nguyên từ và chuẩn từng khối. Kiểm tra sai số đồng nhất chuẩn, độ khớp KD và các baseline. Mẫu P630, giữ đủ gallery, 10.000 bootstrap lớp seed 42. Yêu cầu tăng ≥1,5 điểm trên DD và P376 ở cả hai tập, CI dương, vượt đối chứng âm. Nếu trượt, loại. Không tuning. Lưu thêm biên đúng trừ sai và tỷ lệ ảnh đúng đầu để kiểm tra cơ chế. P242, P375, P871–877, P199 và P247 là các đối chứng gần trong repo.
