# Quy tắc làm việc cho training-free ZS-SBIR

## Chỉ đạo mới nhất từ người dùng,01/12/2026

Người dùng xác nhận: `tạm thời được dùng toàn bộ data unseen, cả ảnh cả nhãn`. Cho phép dùng danh sách tên lớp và nhãn mẫu trong nghiên cứu hiện tại mà không hỏi lại. Quy tắc cũ dưới đây về không dùng tên lớp hoặc nhãn không còn áp dụng khi mâu thuẫn với chỉ đạo này. Vẫn tuyệt đối không gradient/training; mọi tính toán thực nghiệm chạy trên Kaggle offline. Mỗi báo cáo phải nói rõ nhãn được dùng vào construction, lựa chọn cấu hình, chẩn đoán hay evaluation. Đạt điểm nhờ thông tin nhãn không tự chứng minh novelty hay protocol ZS-SBIR tiêu chuẩn.

## Hỏi trước khi vượt phạm vi

Khi một lựa chọn triển khai có thể vượt phạm vi đã thống nhất hoặc có điểm mơ hồ làm thay đổi giả thuyết, protocol, dữ liệu hay kết quả so sánh, hãy hỏi người dùng trong khung chat. Nêu rõ lựa chọn và lý do, rồi chờ người dùng trả lời trước khi viết code cho lựa chọn đó, khởi chạy thí nghiệm hoặc đưa thay đổi lên GitHub. Im lặng không phải là đồng ý.

Áp dụng quy tắc này trước khi đổi backbone hoặc checkpoint, dùng một mô hình bổ trợ khác, đưa thêm dữ liệu hay nhãn vào thuật toán, đổi split hoặc evaluator, chuyển sang suy luận transductive, bật gradient hoặc huấn luyện, hoặc thay đổi phạm vi công bố. Có thể tiếp tục công việc độc lập đã được duyệt trong lúc chờ. Các chi tiết triển khai thông thường trong phạm vi đã rõ có thể xử lý trực tiếp.

## Phạm vi hiện hành

- Dùng cùng một OpenAI CLIP ViT-B/32 đóng băng cho baseline và phương pháp. Mọi thí nghiệm chạy inference, không dùng gradient qua mô hình và không dùng DINO. Có thể đọc paper dùng backbone khác để tham khảo cơ chế.
- Xử lý từng sketch độc lập. Thống kê, prototype và đồ thị dùng gallery ảnh không nhãn. Việc đánh giá dùng nhãn của benchmark sau khi tính điểm truy hồi.
- Dùng các split unseen từ data config và cách tính mAP/P@K trong KD-SBIR. Repo KD-SBIR là tham chiếu cho loader, split và evaluator.
- Từ điển công khai Open Images đã được chấp thuận như một nhánh báo cáo riêng. Không dùng danh sách lớp test Sketchy để chọn từ.
- Ghi rõ các cấu hình được chọn theo điểm trên unseen là kết quả thăm dò.
- Mỗi hướng thí nghiệm mới phải có cơ chế đã được áp dụng trong một bài nghiên cứu tại hội nghị khoa học. Có thể tìm ngoài bảng literature review. Ghi rõ nguồn, cơ chế đã công bố và phần điều chỉnh cần thiết cho SBIR. Các luật tự đặt chỉ có thể xuất hiện như chi tiết phụ của một cơ chế có nguồn, ví dụ để tái lập hoặc bảo đảm ổn định số học.
- Khi chọn phương pháp chính, giới hạn tối đa ba paper cung cấp cơ chế trực tiếp cho phương pháp. Kiểm tra cả các cơ chế được thừa hưởng qua hàm dùng lại và đo ablation để xác định phần đáng giữ. Dùng các mốc tổng hợp từ những đợt trước làm đối chứng nội bộ. Mục tiêu là tiệm cận SOTA, ưu tiên mAP trước precision. Kết quả có thể thấp hơn SOTA.
- Tạo một Git branch `research/<method>` cho từng phương pháp trước khi viết hoặc đẩy mã phương pháp. Các ablation của cùng phương pháp có thể ở cùng branch. Ghi branch, commit và thiết bị của mỗi lượt chấm để tái lập.
- Chạy thực nghiệm trên GPU Google Colab với Sketchy-Ext-1, Sketchy-Ext-2 và TU-Berlin-Ext. Máy local dùng cho mã nguồn, Git, notebook và các số liệu đã lưu. Ưu tiên thông lượng thực tế, chấp nhận sai số làm tròn nhỏ giữa các GPU.
- Chỉ dò tham số trên hai split Sketchy. Chọn theo trung bình của mAP@all trên Ext-1 và mAP@200 trên Ext-2 với trọng số bằng nhau. Khi hòa mAP, dùng trung bình precision. Lưu cấu hình và commit đã chốt trước khi chấm TU-Berlin. TU-Berlin chỉ dùng để đo khả năng chuyển sang bộ dữ liệu khác. Nhãn và kết quả TU-Berlin không tham gia chọn phương pháp hoặc tham số.
- Ưu tiên cơ chế có thể sử dụng giữa các miền ảnh với cùng mã nguồn và tối đa ba công trình cung cấp cơ chế chính. Báo cáo rõ các phép biến đổi hoặc tài nguyên đặc thù cho sketch trong các phương pháp đối chứng.

## Người dùng xác nhận 30/11/2026

Nghiêm cấm gradient và training, kể cả tối ưu pseudo-token qua CLIP đóng băng. Đề xuất OTI đã bị bác bỏ, không còn chờ duyệt. Được triển khai prior art forward-only, thích nghi cho SBIR và đánh dấu novelty thấp, cần phát triển thêm. Mọi inference, decomposition và evaluation chạy trên Kaggle offline; local chỉ đọc/sửa mã và lưu artifact.
