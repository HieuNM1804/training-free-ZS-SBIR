# Phân tán token, hướng đọc và lỗi xếp hạng

19/12/2026 · Ext‑1 phát triển · T4 · CLIP ViT‑B/32 · `research/spatial-write-coupling` trên `4922e206`. [Thiết kế](role_readspread-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_readspread.py) · [CPU](../../../experiments/ext1_pair_replay/role_readspread_report.py) · [Bảng](role_readspread.txt) · [NPZ](role_readspread.npz).

## Hướng đọc đảo chiều chênh lệch

[Ở block 12](role_bindingdepth.md), token X sau ln₁ của sketch ít phân tán hơn photo. Nhưng fixed-prefix đọc 49 patch qua một hướng cụ thể mỗi head. Với H là phép trừ trung bình theo vị trí, logit lₕ = Xwₕ, $s_h^2=\|Hl_h\|^2/49$ và $v=\|HX\|_F^2/49$, chênh log phương sai logit bằng chênh log v cộng chênh log tỷ lệ $s_h^2/v$. Lấy trung bình log trên 12 head, cân bản vẽ trong nguồn, 100 nguồn trong lớp, 25 lớp. Tỷ lệ này phụ thuộc cả hướng và chuẩn cố định của wₕ. Phần chuẩn triệt tiêu trong chênh hai miền.

| Đại lượng | Sketch | Photo nguồn | Δ photo trừ sketch [CI95] | Lớp dương |
|---|---:|---:|---:|---:|
| log v |7,012|7,395|+0,383 [0,350, 0,419]|25|
| log tỷ lệ theo hướng đọc |−6,579|−7,153|−0,574 [−0,643, −0,508]|0|
| log phương sai logit |0,433|0,242|−0,191 [−0,249, −0,130]|2|
| Số patch hiệu dụng của attention trung bình |17,458|20,305|+2,848 [1,888, 3,849]|23|
| Tỷ phần năng lượng value theo vị trí ρ |0,642|0,717|+0,075 [0,059, 0,091]|24|

Tỷ lệ theo hướng đọc lấn át chênh lệch tổng độ phân tán và làm đổi dấu mức ưu tiên cuối. Đây là phép so với **fixed-prefix**, không suy nguyên dấu cho CLS gốc. Thay riêng độ phân tán v của sketch bằng v của ảnh nguồn trong công thức đo làm số ô hiệu dụng giảm từ 17,46 xuống 14,31 ở cả 25 lớp. Thay phương sai logit tổng thể theo trung bình log thì tăng lên 19,45. Chỉ tính độ phủ sau khi biết nguồn, không dùng bất cứ thông số của ảnh khác cho truy hồi. Giả thuyết sửa co hẹp độ phân tán để khớp nồng độ attention bị bác bỏ.

## Phân biệt chỉ dấu tốt với cơ chế gây lỗi

[Thiết kế góc cố định](role_energyclamp-plan.md) · [R](../../../experiments/ext1_pair_replay/role_energyclamp.py) · [z](../../../experiments/ext1_pair_replay/role_energyclamp_z.py) · [CPU](../../../experiments/ext1_pair_replay/role_energyclamp_report.py) · [Bảng](role_energyclamp.txt) · [NPZ R](role_energyclamp.npz) · [NPZ z](role_energyclamp_z.npz).

Viết V = U + D với U lặp lại trung bình 49 value không gồm bias, D là độ lệch vị trí. Đặt ρ = ‖D‖²/‖V‖². U và D trực giao theo Frobenius. Thay cả hai độ dài bằng ‖V‖/√2 ở từng sketch, giữ đúng hướng, tổng năng lượng, mọi trọng số attention, CLS và gallery gốc. Phép can thiệp có ảnh hưởng ở bước attention cuối và những bước phụ thuộc sau đó. Hệ z được tính lại qua MLP với đầu vào đã thay. Hai phương pháp được kiểm tra độc lập. Không dùng thông tin về sketch thứ hai để sửa một sketch.

So chênh AP của hai bản vẽ cùng nguồn có ρ gốc cao trừ thấp. Đo trên 35.852 cặp ở 2.499 nguồn đủ hai sketch, và 2.193 cặp ở 1.390 nguồn có cùng số ô lặp nội dung. Tập sau vẫn có 25 lớp. Cân đều nguồn có cặp hợp lệ trong lớp. Hòa tính 0. Không chọn lại cặp sau can thiệp.

| Cách đọc | Cặp | Chênh ban đầu | Chênh sau khi cố định ρ | Mức giảm [CI95] |
|---|---|---:|---:|---:|
| R |Tất cả|6,673|6,811|−0,138 [−0,228, −0,057]|
| R |Cùng số ô lặp|8,990|9,249|−0,259 [−0,356, −0,161]|
| z |Tất cả|5,974|6,068|−0,094 [−0,161, −0,031]|
| z |Cùng số ô lặp|7,441|7,672|−0,231 [−0,406, −0,068]|

Mức giảm âm tức chênh tăng, ngược dự báo. Xếp hạng 14.179 sketch trên đủ 17.100 photo của R chuyển từ 72,526 xuống 72,087, Δ −0,439 [−0,686, −0,201]. Của z chuyển từ 78,014 xuống 77,908, Δ −0,105 [−0,313, 0,091]. mAP@200 tương ứng đổi −0,330 và +0,033. 14.100/14.179 sketch có ρ gốc lớn hơn 1/2, vì vậy phép can thiệp chủ yếu giảm phần thay đổi ở V. Chỉ bác bỏ việc cố định riêng ρ tại trung điểm giải quyết chênh. Không kết luận ảnh hưởng mọi góc đều bằng không.

## Kiểm tra thông tin bị chuẩn hóa ngay đầu vào

[Thiết kế](role_entrysignal-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_entrysignal.py) · [CPU](../../../experiments/ext1_pair_replay/role_entrysignal_report.py) · [Bảng](role_entrysignal.txt) · [NPZ](role_entrysignal.npz).

Sau khi trừ trung bình kênh của token đầu vào x, gọi u là vector chuẩn hóa độ dài từng patch. Có 513 cặp cùng số ô lặp, cùng nguồn nhưng v(x) và v(u) ưu tiên hai bản khác nhau. AP của phía có v(x) lớn hơn tăng 1,241 [−2,338, 5,098] cho R và 0,971 [−2,339, 4,305] cho z. Hai khoảng đều chứa 0. Không triển khai sửa trực tiếp độ dài đầu vào. Việc thấy chênh lệch đảo dấu tại ln_pre không chứng minh cần đảo ngược phép chuẩn hóa.

Tất cả khoảng dùng bootstrap ghép 25 cụm lớp 5.000 lần seed 42, điều kiện trên mẫu phát triển và gallery cố định. Sai số khi tái tạo attention và value của R bằng 0, khi thay value đối với CLS dưới 2,63 × 10⁻⁶ so với tính trực tiếp. Sai số tỷ lệ ρ mới dưới 3,89 × 10⁻¹⁶, không có trường hợp suy biến. Các bản trùng giữ nguyên. Mọi nhãn, nguồn và đếm ô lặp chỉ dùng cho phân tích sau trích xuất.
