# P272 · Nét lệch ô cần đi qua CLS hay qua lần đọc cuối?

Khóa trước thử. P260 cho thấy chia pha tăng trung bình trên pilot, nhưng dùng nhãn để chọn tốt hơn giữa hai cấu hình cũng chỉ 79,60 và 77,94. Giả thuyết có cạnh tranh giữa thông tin hình dạng đi vào CLS và chi tiết trực tiếp từ patch. Tách đúng hai đường thay vì chọn cấu hình. Một convolution stride 16, không padding, trên RGB 224. Mọi block 1–11 dùng một CLS và patch chỉ nhìn cùng pha cùng CLS. Chặn duy nhất cạnh từ các pha lệch đến CLS, hoặc chặn ở lần đọc cuối. Đối chứng chuẩn lặp lại phase, chỉ đọc 49 patch ban đầu, cùng chặn cả hai, và chạy đúng phép chặn đầu nhưng thay patch mới bằng nội suy. Đối chứng cùng chặn cả hai phải tái hiện Route trong dung sai số. Toàn bộ ảnh dùng RGB gốc. CLI một sketch, photo Route nguyên vẹn, 32.875 từ CLIP, hệ số 90 như P241. Không có thông tin nhãn hay từ khóa đích tại suy luận.

Dự đoán chính là chặn sớm cho phép CLS giữ cấu trúc toàn cục mà vẫn khai thác chi tiết từ 169 vị trí ở lần đọc cuối. Giữ nếu tăng ≥1,5 trên cả hai, hơn chia pha và nội suy có CI95 ghép lớp dương trên từng split. Cần bác bỏ nếu không thắng, hoặc patch nội suy có cùng tác dụng. Khác SeeFine ở chiều truyền tới một CLS, rủi ro trùng prior cao, không nhận novelty cho lưới dày. Đối chứng chỉ được diễn giải theo điều kiện bộ đọc cuối của P241. 40 sketch/lớp như P260. Một lưới duy nhất trong từng cấu hình. Chẩn đoán hai đường liên quan tới chuỗi vị trí được tính chung với các đối chứng, không ghép hai biểu diễn.


## Đánh giá

Loại. Tương tác giữa hai đường là −0,48 và −0,71 điểm, cả hai CI95 âm. Hai đường có lợi ích chồng lấn hoặc tương tác bất lợi trong AP. So với chia pha, chỉ chặn sớm thay đổi +0,10 và −0,02 điểm với CI95 đều qua 0. Chặn cả hai cho sai số AP tuyệt đối trung bình 0,000106 và 0,000084, không bằng hệt từng truy vấn.
