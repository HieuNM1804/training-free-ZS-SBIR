# So với lượng thông tin có sẵn khi chưa biết vị trí nét vẽ

[Đầu đọc tương phản ở block 8](../patch-contrast-subspace/README.md) ưu tiên mạnh một số photo dù thay đổi sketch. Khi chỉ dựa vào chính các patch của một sketch để trừ phản hồi chung, tỷ lệ bình phương chênh lệch điểm chung cho mọi truy vấn có giảm, nhưng độ chính xác theo lớp cũng giảm. Đối chứng tráo vị trí vẫn tìm lại đúng ảnh mẫu nhiều hơn.

## Phép tách

Gọi X, Y là 49 patch đã trừ trung bình vị trí và trung bình tọa độ. Chuẩn hóa ma trận tán xạ Q = XᵀX / ‖XᵀX‖F và P = YᵀY / ‖YᵀY‖F. Lấy s là vector đơn vị sau khi trừ trung bình 49 hệ số nghịch đảo mẫu số ln_pre của sketch. Đặt d = normalize(Xᵀs), D = ddᵀ. Điểm cũ là tích Frobenius ⟨D,P⟩. Hai phép trừ kiểm tra hai lập luận khác nhau.

1. **Kỳ vọng hoán vị.** Với hoán vị đều π của s, E[sπsπᵀ] = (I − 11ᵀ/49)/48. Do đó E[XᵀsπsπᵀX] = XᵀX / 48. Chia kỳ vọng này cho vết của chính nó rồi lấy tích với P cho ⟨Q,P⟩ / tr(Q). Đây là tỷ số hai kỳ vọng. Chuẩn hóa từng hướng rồi mới lấy trung bình sẽ cho đại lượng khác. Ảnh và luồng CLIP giữ nguyên. Kiểm tra trực tiếp đủ 120 hoán vị trên lưới thử 5 vị trí.
2. **Phép chiếu chính.** Đặt α = dᵀQd. Phần của D vuông góc với Q là D − αQ. Điểm mới bằng ⟨D,P⟩ − α⟨Q,P⟩. Phép biến đổi riêng theo sketch này triệt đúng thành phần cùng hướng với ma trận tán xạ của chính sketch. Nếu cả D và Q cùng phản ánh vật thể, phép trừ cũng có thể xóa tín hiệu hữu ích.

Trung bình α đạt 0,825 / 0,826, so với 0,416 / 0,422 khi tráo tương ứng giữa patch sketch và s. Đối chứng PC1 có α = 0,866 / 0,869. Đây là tích vô hướng của hai ma trận chuẩn đơn vị. Không diễn giải α như tỷ lệ năng lượng hay phần trăm sai số được giải thích.

## Kết quả trên mọi truy vấn

| Phép thử | Đúng lớp hạng 1 Ext-1 / Ext-2 | Trúng mẫu top 10 toàn gallery | Tỷ trọng bình phương biên chung |
|---|---:|---:|---:|
| ⟨D,P⟩ | 18,62% / 25,38% | 26 / 7 | 88,24% / 89,83% |
| ⟨Q,P⟩ | 16,41% / 25,20% | 36 / 6 | 87,70% / 89,86% |
| Trừ kỳ vọng hoán vị | 19,99% / 24,30% | 24 / 6 | 86,75% / 87,88% |
| Trừ phần chiếu | 17,00% / 15,67% | 32 / 17 | 70,64% / 68,57% |
| Tráo liên hệ với s rồi trừ phần chiếu | 15,45% / 14,72% | 79 / 93 | 1,69% / 1,72% |

Khi trừ phần chiếu so với điểm ban đầu, độ chính xác lớp hạng đầu giảm 1,62 [−6,02, 9,71] và 9,71 [3,87, 16,29] điểm phần trăm. So với đối chứng tráo vị trí rồi chiếu, tỷ lệ trúng ảnh mẫu thấp hơn 0,33 [0,11, 0,53] và 0,60 [0,39, 0,84] điểm phần trăm. Vì không đạt điều kiện kiểm định trên hai split, không dùng nhánh này cho B1 và TU. Đầu đọc này giữ hướng giữa các kênh nhưng bỏ liên hệ tọa độ giữa sketch và photo. Nó giải quyết một bài toán khác với [đầu đọc quan hệ cặp patch ở hai độ sâu](../relation-origin/README.md).

[Công thức](../../../tf_sbir/conditional_contrast_geometry.py) · [Mã đo](../../../experiments/conditional_contrast_geometry/study.py) · [Ext-1](results/projection-sketchy_1.json) · [Ext-2](results/projection-sketchy_2.json)

Tích Frobenius được tính chính xác bằng nửa trên ma trận đối xứng, nhân √2 ngoài đường chéo. Không lưu ma trận hiệp phương sai của tập đánh giá để hiệu chỉnh. Các thống kê liên truy vấn chỉ mô tả kết quả sau khi xếp hạng. Cùng hai T4, seed 42, CLIP ViT-B/32 đóng băng, 14.179 / 12.694 sketch và 17.100 / 12.552 photo kể cả bản sao. Hạng mẫu dùng trung bình khi hòa, trúng khi nhỏ hơn 11. Khoảng 95% bootstrap theo lớp 5.000 lần, chưa hiệu chỉnh cho lựa chọn sau thăm dò.

```powershell
python -m experiments.conditional_contrast_geometry.verify
python -m pytest -q tests/test_conditional_contrast_geometry.py
```
