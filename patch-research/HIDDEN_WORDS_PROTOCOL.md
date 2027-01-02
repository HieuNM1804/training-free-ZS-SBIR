# Có thể khôi phục từ yếu của photo bằng 16 từ đã biết và hình học CLIP?

## Quyết định

[Hợp hai danh sách](DUAL_LOOKUP_RESULTS.md) đạt gần bằng chấm đủ, nhưng lưu cả vector B, tốn 1.092 byte và chậm hơn chấm đủ fp16. [Tác động ở hạng sau](TAIL_SIDE_RESULTS.md) phần lớn đến từ 16 từ đầu của sketch. [Cận simplex](CENSORED_NAMES_RESULTS.md) quá rộng, không dùng ràng buộc cùng một bộ từ CLIP. [Ép trùng từ giữa các bản](VIEW_AGREEMENT_RESULTS.md) không hiệu quả. Đổi sang thử phục hồi phần còn thiếu của photo với cùng số ID, không thêm biến đổi hình ảnh và không dùng ảnh khác.

## Một phép suy ra

Photo chỉ cung cấp 16 ID I có p cao nhất và 16 xác suất ban đầu, mỗi trường 16 bit. Gọi D là tập còn lại, r=1−Σ_I pᵢ, c=min_I pᵢ. Giữ p theo fp16 rồi tính trong double, kiểm tra r>0 và r<|D|c. T là ma trận 32.875 vector từ của P376. Tâm m là trung bình T trên D. Với vector ẩn v=90B ta có

(Tᵢ−m)·v = log(pᵢ|D|/r) + log(mean_D exp((Tⱼ−m)·v)).

Hạng cuối không âm, chung cho cả 16 phương trình. Đặt nó bằng cận dưới 0, lấy nghiệm chuẩn nhỏ nhất thỏa 16 phương trình tuyến tính còn lại. Đây là xấp xỉ, không đảm bảo khôi phục B. Tạo phân bố trên D theo exp(Tⱼ·v̂), chuẩn hóa đến tổng r, chặn không vượt c bằng chiếu KL lên simplex có trần. Không chỉnh 16 từ đầu. Từ ước lượng, chỉ phục hồi điểm ở 16 tên đầu của sketch. Các từ còn lại nhận mức r/|D| như [đối chứng E+A](TAIL_SIDE_RESULTS.md). Cố định 16 từ theo các thí nghiệm trên, không chọn K. Áp dụng cùng công thức cho gốc và cho bốn bản [đã kiểm chứng](NAME_REMOVAL_RESULTS.md). Không quét nhiệt độ.

## Bác bỏ và đối chứng

So với cắt đơn thuần, chia đều, E+A biết p thật, đủ p, FP, P376, bốn bản và đổi ID vector văn bản bằng cùng hoán vị seed 42. Với bốn bản kiểm thêm chỉ dùng phần chéo chưa điều chỉnh tương quan giữa 16 vector (thay nghịch đảo Gram bằng nghịch đảo đường chéo), chặn vẫn giữ. Nếu không hơn bù đều và tráo ở hai tập hoặc không lấy lại được lợi ở hạng sâu, không theo đuổi truy vấn nhanh. Đối chứng chấm đủ là chuẩn chất lượng. Không đổi tiêu chí +5 và tính mới của [goal](GOAL.md). Không nhận phép nén đơn giản là đóng góp. Xem [Guo và cộng sự](https://arxiv.org/abs/1908.10396), [truy hồi với biểu diễn đặc và thưa](https://arxiv.org/abs/2309.09013).

Khôi phục trong RAM để kiểm tra giá trị của thông tin. 64 byte là dữ liệu đầu vào từng photo, không được xem bộ giải này là chỉ mục nhanh chỉ tốn 64 byte khi chạy. Kiểm tra số học bằng B gốc, sai số ràng buộc, tỷ lệ chạm trần, đối chiếu độc lập từ pixel khi thay sketch và gallery, sai số tuyệt đối dưới 2×10⁻⁴. Đánh giá mAP và precision hai độ sâu, trắng trong 200, hạng đầu tiên, độ bất định bootstrap lớp 10.000 lần. Chấm KD-SBIR mọi bảng trên A100 qua training-free.ipynb. Seed 42 cho phá hòa và bootstrap. Không mở TU-Berlin, giữ mọi ảnh trùng. Tên lớp chỉ dùng sau chấm.
