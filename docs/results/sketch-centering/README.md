# Bản vẽ lệch tâm có làm mất lợi ích của đầu đọc cố định?

Không thay pixel. Từ mỗi ảnh gốc, tính độ tương phản trong 49 patch bằng căn bậc hai trung bình phương sai của ba kênh đầu vào. Chuẩn hóa các số không âm để tổng bằng 1, dùng phân bố đều nếu cả ảnh có độ tương phản trong patch bằng 0. Có một photo như vậy trên mỗi split và vẫn giữ trong gallery. Không có sketch nào như vậy.

Trên lưới 7 × 7 có gốc ở tâm, gọi μ là trung bình tọa độ theo phân bố vừa tính. Độ lệch tâm bằng ‖μ‖. Độ trải bằng căn bậc hai của trung bình bình phương khoảng cách tới μ. Tổng bình phương hai đại lượng bằng trung bình bình phương khoảng cách tới tâm lưới. Đây là đại lượng mô tả phân bố chi tiết, không phải kích thước vật thể được gắn nhãn.

## Dùng nguyên điểm đã tính trước

Lấy chênh lệch AP từng sketch giữa query cố định và query gốc, đều softmax trên đúng 49 patch trong [thí nghiệm toàn bộ Sketchy](../static-patch-read/README.md). Thay đổi này tác động đồng thời sketch, photo và hệ quy chiếu mốc. Chỉ ghép với các thống kê vị trí sau khi chấm xong. Tính hệ số hồi quy trên từng sketch bằng cách trừ trung bình trong nhóm có chung ảnh nguồn ở mọi biến, sau đó đưa đồng thời độ lệch và độ trải vào mô hình. Lặp lại phép ước lượng khi lấy mẫu lại nguyên lớp 5.000 lần, seed 42. Đây là phân tích liên hệ, không phải tác động của việc di chuyển vật thể.

| Đặc điểm tăng một đơn vị trên lưới patch | Thay đổi lợi ích ảnh–ảnh Ext-1 | Ext-2 | Lợi ích kết hợp Ext-1 / Ext-2 |
|---|---:|---:|---:|
| Lệch tâm, so trong cùng ảnh nguồn | −0,097 [−0,456, 0,244] | +0,060 [−0,405, 0,501] | +0,008 / −0,039 |
| Lệch tâm, so trong cùng lớp | −0,085 [−0,415, 0,215] | +0,259 [−0,197, 0,754] | −0,019 / −0,040 |
| Độ trải, so trong cùng ảnh nguồn | −1,024 [−1,813, −0,344] | −1,791 [−2,832, −0,801] | −0,233 / −0,195 |

Không có bằng chứng nhất quán về giảm lợi ích khi bản vẽ lệch tâm. Với độ trải, hệ số âm ở hai split, gợi ý bản vẽ có nét tập trung có thể hưởng lợi nhiều hơn. Đây là quan sát thứ cấp. Độ trải còn liên hệ với mức chi tiết, kích thước và cách người vẽ chọn bộ phận. Không thể tách các nguyên nhân đó từ hồi quy này.

Ở nhóm lệch dưới một patch, có 10.695 / 9.563 sketch và mức tăng AP ảnh–ảnh là 2,958 / 2,398 điểm. Ở nhóm lệch từ một patch, có 3.484 / 3.131 sketch, tăng 3,363 / 2,823 điểm. Hai nhóm có thành phần lớp khác nhau. Mốc một patch chỉ dùng để mô tả. Trong 2.500 / 2.100 nhóm nguồn, có 14.178 / 12.694 sketch có ít nhất một bản vẽ khác cùng nguồn.

[Ext-1](results/centering-sketchy_1.json) · [Ext-2](results/centering-sketchy_2.json) · [Tính đặc điểm](../../../tf_sbir/sketch_centering.py) · [Mã đo](../../../experiments/sketch_centering/study.py). Toàn bộ dòng chuẩn, hai T4 Kaggle, không dùng số đo để thay đổi thuật toán.

```powershell
python -m experiments.sketch_centering.verify
python -m pytest tests/test_sketch_centering.py -q
```
