# Khi hai ảnh đổi vai trò mục tiêu và đối thủ

[Phân tích đối thủ](README.md) thấy một hệ số chỉ dùng photo cũng thắng hơn 60% trên nhóm khó của mỗi sketch. Nhưng mỗi lần so sánh có hai vai khác nhau. Ảnh nguồn luôn được giữ, còn đối thủ phải được bộ lọc cố định xếp cao. Liệu sự đảo chiều giữa hai tín hiệu từ vựng có còn nếu cho cùng cặp vật thể đổi vai?

## Giữ cùng cặp và thay cách đếm

Chạy lại từ pixel hai split Sketchy với mọi hàng photo. Tính xong điểm trên toàn gallery trước khi dùng nhãn, chỉ số nguồn hay thông tin của bất kỳ truy vấn khác. Các thống kê sau chỉ dành cho phân tích cơ chế.

1. Với truy vấn i, lấy xác suất aᵢⱼ để photo nguồn của bản vẽ j xuất hiện trong nhóm đối thủ của i. Giữ quy tắc ở [thử nghiệm trước](../../../experiments/conditional_name_residual/selection.py) gồm chia đều khi hòa ở biên và chọn K trong toàn bộ các đối thủ cùng lớp, gồm cả ảnh trùng và ảnh không có bản vẽ. K bằng 100 / 200. Phép thử toàn lớp gán a = 1. Có thêm hai đối chứng chọn theo bản vẽ khác cùng nguồn hoặc khác nguồn cùng lớp.
2. Chỉ sau bước chọn, xét các cặp có hai nguồn khác nhau và có bản vẽ để đổi vai. Cả hai bản vẽ phải có ít nhất một bản vẽ khác cùng nguồn. Điều này cho phép đo trên 14.178 / 12.694 truy vấn. Nguồn có nhiều bản vẽ có thể đóng góp nhiều cặp. Phép đo phụ dùng trọng số 1/(nᵢnⱼ) cho mỗi cặp bản vẽ nếu hai nguồn có nᵢ và nⱼ bản vẽ. Mọi kết quả chính thức vẫn chấm đủ gallery và truy vấn.
3. Đặt hᵢⱼ bằng 1 nếu i chọn đúng ảnh nguồn của i thay cho ảnh nguồn của j, 0 nếu sai, 1/2 nếu hòa. Giữ nguyên aᵢⱼ trên từng cặp và thay quyết định bằng trung bình của hai chiều. hⱼᵢ lấy từ **điểm riêng của truy vấn j** khi chọn giữa cùng hai photo. Không có phép huấn luyện hay tương tác nào giữa hai sketch khi tính điểm.

```text
T = Σ aᵢⱼ hᵢⱼ / Σ aᵢⱼ
M = Σ aᵢⱼ (hᵢⱼ + hⱼᵢ) / (2 Σ aᵢⱼ)
D = Σ aᵢⱼ (hᵢⱼ − hⱼᵢ) / (2 Σ aᵢⱼ)
T = M + D
```

M cho hai chiều cùng trọng số khi đã chọn một cặp. D bằng 0 khi aᵢⱼ = aⱼᵢ và cũng bằng 0 trên các cặp mà hai sketch cùng đúng hoặc cùng sai. Với điểm chỉ ưu tiên photo, hᵢⱼ + hⱼᵢ = 1 kể cả hòa, nên M luôn bằng 50%. Đổi vai loại chính xác lợi thế này, nhưng M vẫn có thể chịu ảnh hưởng của cách chọn cặp và đặc tính truy vấn. Ghép một đối một bằng dấu tổng biên là phép đo khác. Các kết quả T ở đây cũng có thể khác bảng trước vì nhóm photo có bản vẽ là tập con và cách tổng hợp là tỷ số giữa tổng các cặp.

Ý tưởng tách quyết định chung và mức ưu tiên photo liên hệ với [Where Compositionality Hides](https://arxiv.org/pdf/2611.30538). Bước bổ sung ở đây là giữ nguyên nhóm đối thủ gốc và tách chênh lệch theo xác suất xuất hiện của hai chiều. [Kế hoạch](../../../experiments/conditional_name_residual/direction.py) chọn trước so sánh chính giữa tín hiệu e ngoài ba hướng và Bhattacharyya B đủ từ. Giả thuyết là D giải thích hơn một nửa mức suy giảm của T(e) − T(B) khi chọn đối thủ mạnh theo bản vẽ đang xét. Đo riêng dấu của M(e) − M(B).

## Cùng hỗ trợ, kết luận khác nhau

Có 8.028.486 / 7.693.378 cặp bản vẽ có thứ tự trước khi giới hạn đối thủ. Trong đó 1.434.102 / 3.048.658 lượt đối thủ theo chính bản vẽ ở top K có thể đổi vai. K được áp dụng trước khi kiểm tra có bản vẽ. T và M là phần trăm, D là chênh lệch điểm phần trăm. Các ô dùng cùng trọng số cho cặp bản vẽ.

| Tín hiệu | T theo chiều được chọn | M cân bằng hai chiều | D do chênh hai chiều |
|---|---:|---:|---:|
| Điểm khóa WG | 19,701 / 36,586 | 49,746 / 55,220 | −30,045 / −18,635 |
| B, Bhattacharyya đủ từ | 58,649 / 55,532 | 50,898 / 52,545 | +7,752 / +2,987 |
| U, ưu tiên photo | 66,878 / 60,033 | 50 / 50 | +16,878 / +10,033 |
| B − U | 39,605 / 45,061 | 50,979 / 54,222 | −11,373 / −9,161 |
| Gỡ từ và chuẩn hóa | 50,481 / 51,440 | 51,651 / 52,879 | −1,170 / −1,440 |
| Trừ thêm hướng hằng | 39,907 / 45,972 | 52,854 / 54,960 | −12,947 / −8,988 |
| e, ngoài cả ba hướng | 40,919 / 48,443 | 53,438 / 55,781 | −12,518 / −7,338 |

Trên mọi cặp, e hơn B 3,624 / 4,287 điểm phần trăm. Khi chọn chiều theo WG, e lại kém B 17,730 / 7,089 điểm. Sau cân bằng, e hơn B **2,540 [1,553, 3,657] / 3,236 [2,099, 4,405]** điểm. Ở phép ghép bắt buộc một đối một trên cùng cặp, mức chênh là +3,562 / +2,104 điểm. Chỉ số cuối vẫn có thể chịu ảnh hưởng của thang điểm riêng của từng sketch.

| Thành phần giảm lợi thế của e so với B từ toàn bộ cặp tới nhóm mạnh | Ext-1 | Ext-2 |
|---|---:|---:|
| Tổng | 21,354 | 11,375 |
| Do chọn chiều D(B) − D(e) | 20,270 [16,377, 24,353] | 10,325 [7,282, 13,974] |
| Còn lại khi hai chiều ngang nhau | 1,084 [−0,177, 2,262] | 1,050 [0,029, 1,951] |

Tỷ lệ do chọn chiều là **94,92% / 90,77%**. Khi giảm trọng số của nguồn có nhiều bản vẽ, tỷ lệ tương ứng 95,74% / 93,00%, mức chênh sau cân bằng +2,529 / +3,243 điểm. Các khoảng 95% lấy mẫu lại 5.000 lần theo lớp, seed 42. Các phép đo dùng lại dữ liệu phát triển, chưa hiệu chỉnh nhiều so sánh.

**Giới hạn.** Chiều được chọn là bài toán thực của một sketch. Ở chiều đó e đứng riêng vẫn thua B trên nhóm đối thủ này. Dùng cả hai chiều là công cụ loại thiên lệch khi diễn giải, không phải cách tính thứ hạng mới. Không suy từ con số 94,92% rằng chừng ấy lỗi của CLIP do thiên lệch, hoặc thay đổi trọng số đánh giá sẽ tăng mAP. Chưa xác định nguyên nhân của ưu tiên photo U từ phép thử này.

[Mã](../../../tf_sbir/source_direction_audit.py) · [Ext-1](results/direction-full-sketchy_1.json) · [Ext-2](results/direction-full-sketchy_2.json)

```powershell
python -m pytest tests/test_source_direction_audit.py -q
python -m experiments.conditional_name_residual.verify_direction
```
