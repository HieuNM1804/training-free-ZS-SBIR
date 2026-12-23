# Tiền đăng ký kiểm định trên Ext‑1 phát triển

22/12/2026 · `research/patch-conditional-precision` từ `4922e206`. [Đọc từng patch](role_patchcpu.md) cho thấy khó phân biệt vị trí thật với cơ sở đã trộn khi có nhãn. [Đổi truy vấn chọn cặp](role_patchanchor.md) cho thấy chọn cặp khó có thể đảo kết luận. Vì thế kiểm tra trực tiếp mọi truy vấn trên toàn gallery, không chọn nhóm lỗi.

Giả thuyết H. Nếu hướng CLS dao động mạnh theo vị trí mang thông tin phụ làm sai tên khi vẽ thiếu nét thì giảm phần CLS dọc các hướng đó sẽ cải thiện mAP. Giả thuyết đối nghịch là chúng mang tín hiệu vật thể. Vẫn dùng CLS gốc q, giữ cố định tổng khối lượng attention tới patch và cạnh tự chú ý của từng head ở block 12. Đọc đồng thời cùng địa chỉ i qua mọi head. Đặt P gồm 49 vector đơn vị đi qua MLP, chuẩn hóa và projection của CLIP như thí nghiệm trước. R là P trừ trung bình theo vị trí, C = RᵀR, t = tr(C²)/tr(C). Dùng một phép duy nhất trước từ điển

$$u=\mathrm{unit}\{(I+C/t)^{-1}q\}.$$

C bằng 0 thì giữ q. Ngưỡng t là trị riêng trung bình có trọng số theo năng lượng. Không chọn bằng điểm. Đối chứng đảo dấu tiếp tuyến v = 2(qᵀu)q − u ở cùng góc quay, không thêm nhánh khi chấm. Kiểm tra giải đúng hệ, chuẩn và góc. Điều kiện giữ H trên từng baseline là u tăng ≥1,50 mAP@all và cả u−q, u−v đều có cận dưới CI95 dương. Nếu v tăng ≥1,50 và ổn định thì chỉ coi là chỉ dấu cho giả thuyết đối nghịch. Không dò cường độ, không cứu bằng fusion.

T4 số 0 B1 601 và số 1 Z 32.875. Cùng CLIP đóng băng và một lượt RGB mỗi sketch, không gradient hoặc ảnh khác. Giữ nguyên toàn bộ photo và phép chấm. 14.179 sketch, 17.100 photo. Bootstrap ghép 25 lớp 5.000 lượt seed 42. Đây là can thiệp vào không gian đã chiếu rồi mới tra từ điển. Không suy diễn phương sai là nhiễu hay đo độ bất định đã hiệu chuẩn. Hệ nghịch đảo có chính quy là phép đại số quen thuộc. Chưa xác nhận novelty.

Nguồn cho phép nghịch đảo có chính quy là Generalized Max Pooling, Murray và Perronnin, CVPR 2014. Bài gốc giải hệ từ moment bậc hai của descriptor cục bộ để cân đối đóng góp vào vector tổng hợp. Ở đây thay vế phải bằng CLS có sẵn và dùng moment đã trừ trung bình của các lần đọc vị trí. Cần phân biệt nguồn gốc phép toán với tính mới của giả thuyết. Cả hai tiến trình đầu dừng tại torch.linalg.solve trên T4 trước khi chấm. Chuyển riêng hệ 49 chiều sang CPU trong cùng tiến trình Kaggle, giữ float64. Coi tổng bình phương dưới 1e−24 là suy biến.
