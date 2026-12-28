# Đối chiếu nghiên cứu cho thí nghiệm top 32, 27/12/2026

[Danh mục 33 nguồn gốc](top32-papers.csv) ghi đường dẫn, tiêu đề và mức đọc. Đã truy cập phần phương pháp hay phân tích của 16 bài, 17 bài khác mới đối chiếu qua abstract. Các mã dưới đây là arXiv ID. Danh mục dùng để kiểm tra tiền lệ và tìm phép thử, chưa bảo đảm bao phủ mọi công trình. Các thí nghiệm đều dùng một CLIP ViT-B/32. Chỉ đánh giá trên hai split phát triển. Không dùng TU-Berlin.

## Bài toán và điều kiện

CLIP (2103.00020) cho phép đổi ngôn ngữ mô tả mà không học trọng số. CLIP for All Things SBIR (2303.13440), 2401.04860 và SeCo-SBIR (2608.03120) đặt câu hỏi về thích nghi giữa miền và học prompt. Việc học tham số theo nhiệm vụ hoặc tối ưu lúc suy luận như CoCoOp và TPT (2203.05557, 2209.07511) nằm ngoài giao thức. I-JEPA (2301.08243) gợi ý kiểm tra thông tin ở một vị trí từ ngữ cảnh khác, nhưng đòi học bộ dự đoán. P297 chỉ dùng các head có sẵn kiểm tra chéo và thất bại.

## Tín hiệu cục bộ

MaskCLIP (2112.01071), CLIP Surgery (2304.05653), SCLIP (2312.01597), ClearCLIP (2407.12442) và ResCLIP (2411.15851) nghiên cứu cách đọc value, sửa liên kết trong attention hoặc điều chỉnh residual để có bản đồ dày. Gandelsman và cộng sự (2310.05916), TraceCLIP (2607.26107) đã tách đóng góp lớp, head hoặc đường patch vào CLS. Chỉ đổi cách gộp chưa đủ tạo novelty. P297 chọn head khác để xác nhận vùng của từ và P300 tách tín hiệu ở đầu vào. Cả hai không tăng AP. Quan hệ bậc hai của neuron (2406.04341) cảnh báo P295 loại một neuron chưa loại được tác dụng tương tác. Vị trí (2604.05971), register (2309.16588, 2611.40443), hình học patch (2603.21528) gợi ý kiểm tra quyết định trên cặp lớp khó sau khi kiểm soát thiên lệch chọn mẫu. P299 không chứng minh được lợi ích thay block.

## Chọn từ và chuyển miền

FreeDom (2412.03297) dùng truy hồi từ và có mở rộng bằng bộ nhớ thị giác. CaSED (2306.00917) lọc từ từ các caption gần ảnh. SpLiCE (2402.10376) dùng từ điển để giải thích biểu diễn bằng tổ hợp thưa. Cơ chế P303 kiểm tra cách giải thích sketch bằng một cặp hướng rồi lấy tổng xác suất theo từ đi kèm. Ưu điểm là chỉ cần ma trận văn bản có sẵn. Rủi ro là một chi tiết đúng có thể che phần còn lại, như cảnh báo về hợp thành trong 2602.23906. Không dùng caption, bộ nhớ ảnh, truy vấn khác, bộ phân lớp học thêm hoặc đổi photo.

## Hình học và kiểm soát sai lệch

Mind the Gap (2203.02053), IsoCLIP (2603.19862), các phân tích 2609.01103, 2609.36101 và 2612.33336 đặt ra câu hỏi liệu đổi khoảng cách miền có đổi hạng từng ứng viên. 2611.30538 cho ví dụ về sự khác biệt giữa hai chiều quyết định. P298 cho thấy thu hẹp danh sách ứng viên còn nhầm, P299 dùng hiệu hai hiệu để trừ mọi độ lệch từ cố định. Một số phương pháp như QB-Norm (2112.12777) và DRC (2609.29358) có thể dùng thống kê dữ liệu khác. Không dùng chúng trong suy luận đơn ảnh. Cần đo tỷ lệ từ đúng được cứu và mAP mất ở cả các sketch đã đúng và nhóm thiếu tên. Kết quả oracle ở P301 và P302 vẫn cần nhãn. Chưa chứng minh được khả năng chọn từ thay thế chỉ từ sketch.
