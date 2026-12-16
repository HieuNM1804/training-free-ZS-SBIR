# Tín hiệu nhận dạng lớp và ảnh nguồn ở từng bước của ViT

## Cách đo trên Sketchy Ext‑1

Hai đầu đọc cố định quan sát cùng một lượt suy luận. Với patch, đưa bảng 49 token ở mỗi trạng thái vào hàm đọc fixed-prefix của block 12. Dừng ở đầu vào block 12. Với CLS, chiếu qua LayerNorm và phép chiếu thị giác cuối ở mỗi trạng thái. Các đầu đọc không được học lại cho từng tầng. Mỗi quỹ đạo gồm đầu vào ban đầu và hai quan sát sau attention, sau MLP cho từng block. Với đầu đọc patch có 23 trạng thái, với CLS có 25. Các trạng thái trung gian có thể không hợp với đầu đọc cuối. Không đồng nhất khả năng đọc ra qua phép đo này với toàn bộ thông tin mà tầng lưu trữ.

- **Tách lớp** là xác suất một photo cùng lớp khác ảnh nguồn có cosine cao hơn một photo khác lớp, lấy đều từng nhóm. Tại mỗi query dùng đủ mọi cặp, không lấy mẫu.
- **Tách nguồn** là xác suất ảnh nguồn có cosine cao hơn một photo khác cùng lớp. Các trường hợp đồng điểm được tính một nửa. Cả hai xác suất đều là chẩn đoán sau xếp hạng, không phải AP.
- Biên cosine trung bình dùng chính các cặp đó. Với $x$ là vector sketch và $y$ là hiệu hai vector trung bình của nhóm photo đối chiếu, thay đổi biên được phân rã chính xác thành $(x_1-x_0)^\top(y_1+y_0)/2 + (x_1+x_0)^\top(y_1-y_0)/2$. Số hạng đầu đo phần thay đổi do sketch, số hạng sau do photo. Chỉ dùng nhãn và nguồn để tính số liệu sau khi mã hóa.

## Quan sát theo tầng

| Trạng thái của 49 patch | Tách lớp | Tách nguồn | Biên cosine theo lớp | mAP chính thức |
|---|---:|---:|---:|---:|
| Sau attention 10 | 87,77% | 67,28% | 0,1555 | Chưa chấm |
| Sau MLP 10 | 93,74% | 65,11% | 0,2863 | 66,86 |
| Sau attention 11 | 92,38% | 62,99% | 0,2238 | 61,90 |
| Sau MLP 11, đầu đọc chuẩn | 93,72% | 62,94% | 0,3266 | 69,16 |

MLP 10 làm xác suất phân lớp tăng 5,97 điểm phần trăm [4,53, 7,52] trong khi khả năng phân biệt nguồn giảm 2,18 [−3,25, −1,10]. Hai xác suất này bộc lộ một đánh đổi. Mặc dù xác suất phân lớp sau MLP 10 và MLP 11 gần bằng nhau, AP khác nhau vì thứ tự ở đầu danh sách có ảnh hưởng lớn tới AP.

**Đối chiếu theo metric đích.** Với đầu đọc cố định, attention 11 làm giảm 4,97 mAP [−7,14, −3,13]. MLP ngay sau đó tăng 7,26 [4,53, 9,99]. Hiệu ròng của cả block là +2,29 [−0,06, 4,70] so với đầu vào block. Cùng lúc, tỷ lệ tìm đúng photo nguồn trong top 10 trên đủ gallery giảm 1,22 điểm phần trăm [−1,80, −0,64]. Các khoảng là bootstrap ghép cặp 5.000 lần theo 25 lớp, seed 42, tập phát triển. Các quan sát trung gian là thăm dò, chưa điều chỉnh cho nhiều so sánh.

**Tách phía truy vấn và gallery.** Gọi $Y_{ij}$ là AP khi sketch ở đầu hoặc cuối block 11 theo chỉ số $i$ và photo theo chỉ số $j$. Biểu diễn cả hai luôn được tạo độc lập. Bốn giá trị trung bình $Y_{00},Y_{10},Y_{01},Y_{11}$ lần lượt là 66,86, 68,21, 65,22 và 69,16. Khi chia đều tương tác theo hai thứ tự thay thế, phía sketch đóng góp +2,64 [0,64, 4,67] và phía photo −0,34 [−1,90, 1,32]. Thành phần tương tác $Y_{11}-Y_{10}-Y_{01}+Y_{00}$ bằng +2,60 [0,28, 5,09]. Không đủ căn cứ bỏ block ở photo.

**Giới hạn suy luận.** Các chênh lệch ở trên là giữa các điểm dừng trên đường tính toán gốc. Chúng chưa cho biết MLP sẽ hoạt động thế nào khi thay đổi attention cấp đầu vào cho nó. Muốn xác định tương tác cần can thiệp cùng block và chấm dưới cùng một đầu đọc.

## Kiểm tra và tái lập

[Các phép đo từng tầng](trajectory.csv) và [đối chứng block 11](last-patch-block.csv) được tạo bằng các module [trajectory](../../../experiments/ext1_visual_error_audit/trajectory.py), [distinction](../../../experiments/ext1_visual_error_audit/distinction.py), [transition](../../../experiments/ext1_visual_error_audit/transition.py). Sau khi [phục hồi cache](restore.md), chạy lần lượt trajectory với đối số sketch hoặc photo, distinction với patch hoặc cls, transition với natural hoặc endpoints. Mỗi lệnh nhận thêm mã commit ở cuối. Sau khi lưu bảng số, chạy trên CPU bằng lệnh

~~~powershell
python -m experiments.ext1_visual_error_audit.trajectory_report
~~~

Trạng thái cuối của đầu đọc patch trùng embedding zero-data. Sai số cộng hai phía nhỏ hơn $7\times10^{-16}$ trên biên cosine. Khi thay đổi kích thước lô nhân ma trận float32 để đo các xác suất, hạng trong lớp của 13/14.179 nguồn lệch tối đa một vị trí so với cách chấm full gallery. Tệp so sánh nội lớp cũ lệch tối đa một vị trí ở 4 nguồn. Đã kiểm tra riêng AP, P@100 và hạng nguồn của 14.179 truy vấn bằng kích thước lô gốc 64, trùng chính xác với mốc đã lưu. Không điều chỉnh điểm vì sự khác biệt này.
