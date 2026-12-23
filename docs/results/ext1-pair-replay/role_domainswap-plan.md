# Độ khó chung của bản vẽ và phần riêng khi chuyển miền

22/12/2026 · Kiểm tra chẩn đoán trên Sketchy Ext‑1 · Kaggle T4 · `research/matched-domain-contrast` trên `4922e206` · Cùng CLIP ViT‑B/32. Kết quả [liên hệ qua nhiều đầu đọc](role_signaltransfer.txt) cho thấy B1, R và z đồng ý về thứ tự AP hai bản vẽ cùng nguồn trong khoảng 76% số cặp đã ghép độ lặp. Điều này có thể là vấn đề nhận diện chung của từng sketch, cũng có thể là sai khác hệ thống khi đối chiếu với photo.

## Tách hai miền trên các danh tính vật thể được ghép

Tính riêng từng ảnh, chỉ dùng nhãn và ID ở chẩn đoán sau trích xuất. Giữ phép chấm chuẩn R và fixed-prefix trên đủ gallery photo để đối chiếu. Dùng thêm thống kê trên ma trận tích vô hướng gốc giữa mọi hình thức thể hiện của 2.500 ảnh nguồn. Không thay evaluator chuẩn hoặc dùng bất kỳ biểu diễn nào của một ảnh khác để thay đổi truy vấn. Xét đủ bốn quan hệ SS, SP, PS, PP, trong đó S là bản vẽ và P là photo nguồn. Phép thử này không đưa ra cấu hình truy hồi. Không chọn mô hình theo kết quả.

Sau khi chấm, với mỗi phần tử làm mốc quan sát, đặt trọng số thống kê của những mục cùng chính nguồn bằng 0 để loại lợi ích khớp danh tính. Mỗi nguồn khác đóng góp khối lượng 1, chia đều giữa các hình thức biểu diễn trong miền đang xét. Do đó mỗi miền so 99 nguồn dương với 2.400 nguồn âm giống nhau. Mọi sketch đều tham gia. Tổng không bỏ ảnh khỏi chỉ mục hoặc mAP chính thức. Với b là khối lượng đồng lớp, m là tổng khối lượng đã thấy qua một ngưỡng điểm, tính trung bình b/m tại ngưỡng của các mục đồng lớp theo trọng số nói trên. Tính tất cả điểm bằng nhau trong cùng một ngưỡng. Dùng điểm float32 trước phép biến đổi evaluator. Gọi trị này là A, báo theo điểm phần trăm để phân biệt với mAP chính thức.

So sánh A trên cùng bộ danh tính. Tương tác giữa hai miền là (SS + PP − SP − PS)/2. Giá trị dương cho biết so khác miền thường khó hơn, sau khi cân bằng việc đọc mỗi miền ở mỗi bên. Báo cả SS − SP và PP − PS để tránh ngộ nhận khi một miền làm mục đối chiếu luôn dễ hơn. Xác nhận riêng bằng biên tuyến tính là điểm trung bình cặp đồng lớp khác nguồn trừ điểm trung bình khác lớp. Hiệu tương tác tuyến tính tương đương nửa tích chéo của hiệu hai biểu diễn cùng nguồn đã trừ nền giữa lớp. Phép đo này triệt tiêu dịch chuyển miền chung trong mô hình cộng tính, còn tương tác thứ hạng có thể do phi tuyến. Diễn giải trên chính biểu diễn từng phương pháp.

## Kiểm tra chính

Dùng R và fixed-prefix zero-data. Kiểm tra trước giả thuyết nếu thiếu hụt của sketch có ρ thấp đặc thù cho chuyển miền thì mức chênh giữa bản có ρ cao và thấp trong SP phải lớn hơn SS qua CI95 ở R. Ưu tiên 2.193 cặp cân bằng số ô lặp, đối chiếu tất cả 35.852 cặp. Báo cùng chênh ở fixed-prefix, và tương tác toàn bộ bốn quan hệ. Nếu SS cũng chênh rõ và SP − SS không dương, không dùng ρ làm bằng chứng về thất bại đặc trưng cho chuyển miền. Dùng 5.000 bootstrap ghép cụm lớp, seed 42, cân đều trong nguồn rồi trong lớp, giữ tập đối chiếu cố định. Chênh của tương tác giữa hai cách đọc cho biết tăng mAP đi cùng giảm hay tăng sai khác chuyển miền theo thước đo này.

Kết quả chỉ có giá trị trên quan hệ được quan sát. Nguồn có bản vẽ chưa chắc đại diện cho mọi photo mở rộng. Định nghĩa trọng số không loại bỏ khác biệt số bản mô tả một nguồn. Dùng thêm trung bình theo nguồn của biên tuyến tính để kiểm soát đúng kỳ vọng. Không gán nhân quả cho so sánh quan sát.
