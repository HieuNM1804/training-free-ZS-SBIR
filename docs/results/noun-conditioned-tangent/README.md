# Bỏ phần thị giác mà hai ảnh cùng gắn với một từ có ích không?

Khi hai ảnh cùng có xác suất cao cho một từ, cosine patch có thể lặp lại bằng chứng ngôn ngữ. Thử nghiệm kiểm tra trực tiếp giả thuyết này bằng cách bỏ phần chiếu của hai vector patch lên hướng thị giác của từng từ trước khi tính cosine. **Bỏ phần này làm giảm mAP ở cả hai pilot.**

Với 4.096 photo seen đã cố định, gọi vᵢ là vector patch đã chuẩn hóa và pᵢⱼ là xác suất CLIP của từ công khai j cho ảnh i. Trục aⱼ là hướng của tổng pᵢⱼ(vᵢ − mean(v)). Với mỗi ảnh truy hồi x, đặt rⱼ(x) = x − (x·aⱼ)aⱼ. Hạng tử ảnh–ảnh trở thành tổng cosine giữa rⱼ(x) và rⱼ(y) có trọng số pⱼ(x)pⱼ(y). Các thành phần B1 và hiệp phương sai giữ nguyên. Trục dùng các mốc cố định, không được ước lượng lại trên gallery. Cách nhân ma trận cho sai lệch tối đa 5,97 × 10⁻⁸ so với dựng từng vector trực tiếp trên các cặp kiểm tra.

| Thí nghiệm | Ext-1, 800 sketch | Ext-2, 672 sketch |
|---|---:|---:|
| Phản chiếu và B1 đầy đủ | 76,2522 | 76,0530 |
| Bỏ trục từ rồi chuẩn hóa | 75,7817 | 75,6027 |
| Bỏ trục từ, giữ độ dài còn lại | 75,9720 | 75,6347 |
| Hoán vị trục giữa các từ | 76,2401 | 76,0555 |
| Hoán vị photo khi dựng trục | 76,2479 | 76,0535 |
| Chỉ đồng thuận từ nhân cosine patch | 75,7529 | 75,7210 |
| Như hàng trên, bỏ trục từ rồi chuẩn hóa | 72,2691 | 74,3795 |

Đối chứng hoán vị gợi ý phần trùng hướng với từ chứa thông tin ảnh có ích. Cỡ mẫu hiệu dụng theo từ có trung vị 43,66 ảnh và phân vị 5% là 7,02 ảnh. Nhiều trục có thể chưa ước lượng tốt. Thử nghiệm chưa loại trừ mọi dạng dư thừa giữa hai nhánh.

Mỗi pilot lấy 32 sketch mỗi lớp theo quy tắc lưu sẵn, giữ đủ 17.100 và 12.552 dòng photo gồm cả các ảnh trùng. Không đưa giả thuyết này sang TU-Berlin. [Công thức](../../../tf_sbir/noun_conditioned_tangent.py) · [Mã chạy](../../../experiments/noun_conditioned_tangent/study.py) · [Ext-1](results/tangent-sketchy_1.json) · [Ext-2](results/tangent-sketchy_2.json)
