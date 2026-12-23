# Phụ thuộc của z vào 601 tên Open Images

22/12/2026 · `research/z-without-open-images` trên `4922e206` · Chỉ Sketchy Ext‑1 phát triển. Đối chứng do người dùng yêu cầu. Không thay mô hình. Cố định hai câu, 100 cosine, CLS CLIP gốc, 14.179 truy vấn và đủ 17.100 ảnh, kể cả trùng. Nhãn chỉ sau khi có điểm. Không dò tham số.

Thử chính E lấy chính xác các cột từ vị trí 601 của [z](refine_measure.md), tính lại softmax trên 32.520 mục cho từng ảnh rồi nhân vô hướng. Khi prior đều, z = p. Đối chứng N tạo bằng tokenizer CLIP hoàn toàn độc lập với Open Images, giữ cả các từ trùng tự nhiên. So N với hợp U đồng đều để tách việc thêm các tên độc quyền. So U với z để tách riêng tiên nghiệm 50/50. Giữ [kết quả N, W và B1 có sẵn](native_support.txt) làm tham chiếu. Kiểm tra bất định do hòa điểm với cận AP tốt và xấu nhất của từng truy vấn. Không đổi evaluator. Bootstrap ghép 25 cụm lớp, 5.000 lần seed 42 cho mAP@all và P@100. Báo cả dấu hiệu ứng theo lớp. Chỉ kết luận lợi thế ổn định khi CI không qua 0. Không dùng các hiệu này để chọn prior.

## Ràng buộc bổ sung trước khi tái lập độc lập

Từ thời điểm người dùng chốt một từ điển, giữ duy nhất 32.875 từ tương thích [a-z]+ mã hóa thành chính một token trong tokenizer CLIP. Không dùng Open Images để lọc từ, đặt trọng số hay tính điểm. Hai mẫu câu duy nhất được mã hóa trực tiếp. Giữ nguyên các mốc cũ làm lịch sử. Kiểm tra lại N từ checkpoint văn bản, dùng đúng CLS ảnh đã lưu. Đối chiếu bản cũ bằng sai số AP và P@100. Để giải thích, lấy lại ba truy vấn đã minh họa trước đó. Chỉ đọc nguồn, ảnh đúng và sai sau khi chấm. Không dùng kết quả làm điều kiện chọn lại từ điển.
