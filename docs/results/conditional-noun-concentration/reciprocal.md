# Vì sao giữ photo cố định cho kết quả khác giữ sketch cố định?

[Thử nghiệm ban đầu](README.md) thay photo bằng mọi đối thủ trong gallery, còn lượt thay sketch chỉ có những ảnh nguồn đã được vẽ. Sự khác nhau về ứng viên có thể giải thích chênh lệch. Ở đây so đúng hai cặp (sketch i, photo i) và (sketch j, photo j) trong cả hai chiều.

Dùng toàn bộ bản vẽ từ hai split. Chọn mỗi ID ảnh nguồn cùng trọng số rồi chia đều cho từng bản vẽ của nó. Thực hiện cho cả hai phía. Đối thủ luôn khác ID nguồn. Thống kê riêng cùng lớp và khác lớp, lấy cả hai thứ tự i và j. Không dùng tên tệp, liên kết nguồn hay nhãn lớp để tính các điểm x. Đây là phép chẩn đoán ghép cặp, không thay đổi gallery gốc hoặc điểm benchmark.

## Ba đại lượng trong một bảng 2 × 2

Gọi xᵢⱼ là điểm của sketch i với photo j. Đặt

```text
m = (xᵢᵢ + xⱼⱼ − xᵢⱼ − xⱼᵢ)/2
a = (xᵢᵢ + xⱼᵢ − xᵢⱼ − xⱼⱼ)/2
b = (xᵢᵢ + xᵢⱼ − xⱼᵢ − xⱼⱼ)/2
```

m dương khi cách ghép thật thắng cách ghép chéo. a đo ưu thế chung của photo i trên hai sketch. b đo ưu thế chung của sketch i trên hai photo. Giữ sketch i cho biên m+a. Giữ photo i cho m+b. Đổi vai i và j cho m−a và m−b. Do đó **trung bình biên bằng nhau chính xác** dù xác suất thắng có thể khác. Nếu một ưu thế chung lấn át m, một trong hai lượt sẽ đổi người thắng. Độ lớn trung bình của a² hoặc b² là mô tả phụ, không tự quyết định xác suất đổi dấu.

## Đối thủ khác lớp

Mỗi ô là tỷ lệ thắng %, Ext-1 / Ext-2. Hòa được nửa điểm. C là xác suất trùng tên lần nữa khi đã biết có một lần trùng tên. Cᵧ là xác suất hai lần rút từ cùng phân bố photo ra một tên.

| Điểm | Giữ sketch | Giữ photo | Ghép đúng cả hai |
|---|---:|---:|---:|
| C | 69,946 / 68,171 | 88,780 / 87,749 | 93,752 / 92,827 |
| C−Cᵧ | 85,658 / 82,842 | 88,780 / 87,749 | 93,752 / 92,827 |
| C/Cᵧ | 81,649 / 80,408 | 88,780 / 87,749 | 91,478 / 91,093 |
| W | 95,944 / 95,688 | 97,045 / 96,506 | 99,375 / 99,089 |
| B1, k=601, β=30 | 95,128 / 94,687 | 96,899 / 95,983 | 99,367 / 99,132 |
| G | 96,453 / 95,286 | 97,384 / 96,230 | 99,630 / 99,350 |
| WG | 96,978 / 96,150 | 97,781 / 96,739 | 99,607 / 99,284 |

1. Với C, giữ photo có lợi 18,834 [12,704, 25,382] / 19,577 [12,640, 26,648] điểm phần trăm. Dùng chính các đối thủ đó ở cả hai chiều vẫn thấy chênh lệch. Với WG chênh lệch chỉ 0,803 / 0,589 điểm.
2. Trung bình a² của C là 0,1620 / 0,1654 so với b² là 0,0243 / 0,0233. Trừ Cᵧ làm a² giảm còn 0,0274 / 0,0290. Từng m và b giữ nguyên vì phép trừ chỉ phụ thuộc cột. Tỷ lệ thắng khi giữ sketch tăng 15,712 [8,091, 23,483] / 14,670 [5,003, 24,259] điểm.
3. Chia cho Cᵧ dương giữ nguyên thứ tự trong cột và thu hẹp chênh lệch xuống 7,131 / 7,341 điểm. Khác với phép trừ, phép chia có thể làm đổi nghiệm ghép cặp.

Khoảng 95% lấy mẫu lại lớp của truy vấn trong khi giữ cố định các đối thủ. Cặp có thể chung ảnh, và chênh lệch theo lớp đối thủ chưa được lấy mẫu độc lập.

## Đối thủ cùng lớp

Tỷ lệ ghép đúng của C và C−Cᵧ đều là 48,298 / 47,138%, trong khi G đạt 72,268 / 74,774%, WG đạt 65,058 / 66,130%. Phép trừ sửa thiên lệch ưu tiên photo ở bài toán khác lớp nhưng không tạo tín hiệu nhận diện nguồn cho C. Ba dự đoán giữa lớp đều đúng. Không thể suy ra từ đó rằng sửa C sẽ cải thiện AP trên gallery. [Kiểm tra dấu của thay đổi](change.md) đo trực tiếp hệ quả này.

[Mã chấm](../../../experiments/conditional_noun_concentration/reciprocal.py) · [Phân rã](../../../tf_sbir/reciprocal_word_decomposition.py) · [Ext-1](results/reciprocal-sketchy_1.json) · [Ext-2](results/reciprocal-sketchy_2.json)

```text
python -m experiments.conditional_noun_concentration.verify_reciprocal
```
