# Bỏ ràng buộc khớp vị trí có giữ được tín hiệu vật thể?

Khi hai ảnh có cùng vật ở vị trí khác nhau, so từng cặp tọa độ có thể gây thiệt cho ảnh đúng. Thử dùng độ tương phản của sketch để chọn một hướng đặc trưng, rồi đo xem các patch photo có khác nhau theo hướng đó hay không. Đổi vị trí các vector của photo sau khi mã hóa không làm đổi điểm. Tuy nhiên **ghép sai vị trí nét vẽ trong sketch lại tìm đúng photo mẫu nhiều hơn** trên cả hai split. Chưa đạt điều kiện ghép nhánh này với B1.

## Phép thử

Gọi X và Y là ma trận patch của sketch và photo ở block 8. Trừ trung bình tọa độ của từng patch, sau đó trừ trung bình 49 patch theo từng chiều. Trên sketch, lấy r là [hệ số nghịch đảo mẫu số ln_pre](../depth-asymmetry-controls/README.md) của từng vị trí. Điểm được tính từ hai biểu diễn độc lập.

```text
d = normalize(Xᵀ(r − mean(r)))
C = YᵀY / ‖YᵀY‖F
S = dᵀ C d = ‖Yd‖² / ‖YᵀY‖F
```

Biến đổi r thành ar + b với a khác 0 không đổi điểm. Dấu d không quan trọng. Ma trận C có thể lưu bằng thừa số 49 × 768, không cần dựng ma trận đặc 768 × 768. Mọi điểm nằm trong [0,1]. Bất biến với hoán vị patch ở đầu đọc photo không đảm bảo bất biến khi đổi vị trí vật trong ảnh đưa vào CLIP. Vị trí đã ảnh hưởng tới các block trước.

[Kernelized Subspace Pooling](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wei_Kernelized_Subspace_Pooling_CVPR_2018_paper.pdf) là tiền lệ dùng không gian con của đặc trưng cục bộ. C ở đây là ma trận tán xạ chuẩn hóa, giữ trọng số các trị riêng. Phần thử riêng là phép đọc bất đối xứng bằng một hướng do r của từng sketch tạo ra.

## Điểm theo lớp và theo ảnh mẫu

| Phép thử | Hạng đầu đúng lớp Ext-1 / Ext-2 | Trúng mẫu top 10 toàn gallery | Trúng mẫu top 10 nội lớp |
|---|---:|---:|---:|
| d và C | 18,62% / 25,38% | 26 / 7 | 357 / 320 |
| Tráo liên hệ giữa r và patch sketch | 17,98% / 21,65% | 73 / 54 | 511 / 453 |
| Dịch vòng 137 chiều của d | 3,58% / 3,03% | 20 / 7 | 391 / 353 |
| Thay d bằng hướng PC1 | 16,38% / 22,52% | 27 / 7 | 383 / 353 |
| Thay d bằng hướng trung bình patch | 0,28% / 0,99% | 1 / 4 | 179 / 131 |
| Tạo d từ sketch trước block 1 | 3,42% / 4,45% | 5 / 12 | 360 / 320 |
| Đảo vai trò d và C | 14,78% / 22,93% | 28 / 11 | 482 / 388 |
| d và chỉ PC1 của photo | 18,71% / 27,56% | 24 / 9 | 314 / 235 |

Trong phép so ban đầu, trung bình điểm các ảnh cùng lớp trừ trung bình khác lớp là 0,02628 / 0,02766 khi không tính photo mẫu vào vế đầu. Tráo r giảm chênh lệch còn 0,01297 / 0,01324. Nhưng trung bình đúng lớp trừ trung bình 100 ảnh sai có điểm cao nhất giảm xuống −0,23761 / −0,24078 với vị trí thật, so với −0,11209 / −0,11531 khi tráo. Khoảng cách trung bình giữa hai lớp không đủ dự đoán thứ tự ở đầu danh sách.

Số lượt trúng mẫu toàn gallery khi dùng r thật thấp hơn đối chứng tráo 0,331 [0,194, 0,482] và 0,370 [0,212, 0,563] điểm phần trăm. So với cách [giữ liên hệ tọa độ 0 × 8](../relation-origin/README.md), số lượt trúng giảm từ 676 / 769. Hai cách này khác cả độ sâu lẫn cách đọc. Không thể quy toàn bộ mức giảm cho việc mất tọa độ.

[Mã tính](../../../tf_sbir/patch_contrast_subspace.py) · [Chẩn đoán](../../../experiments/patch_contrast_subspace/study.py) · [Ext-1](results/axis-sketchy_1.json) · [Ext-2](results/axis-sketchy_2.json)

## Dùng ảnh seen để dự đoán photo được ưu tiên

Nhánh gốc có 88,24% / 89,83% bình phương biên xếp hạng chung giữa các truy vấn. [Querybank Normalisation](https://arxiv.org/pdf/2112.12777) nêu rủi ro khi phân bố ngân hàng tham chiếu khác phân bố truy vấn. Kiểm tra điều này bằng chính 4.096 photo seen cố định. Từng ảnh mốc cho một hướng dₐ. Đặt M = meanₐ dₐdₐᵀ và trừ tr(MC) khỏi S. Kết quả đúng bằng trừ trung bình điểm trên 4.096 hướng tham chiếu. Phép thử không truy cập sketch khác. Đối chứng đẳng hướng dùng kỳ vọng của hướng đều trên không gian 767 chiều đã trừ trung bình đặc trưng.

| Phép tính | Tỷ lệ bình phương biên chung | Hạng đầu đúng lớp | Trúng mẫu top 10 |
|---|---:|---:|---:|
| Gốc | 88,24% / 89,83% | 18,62% / 25,38% | 26 / 7 |
| Trừ đáp ứng mốc | 88,64% / 88,80% | 17,29% / 24,88% | 29 / 11 |
| Hướng mốc đẳng hướng | 88,34% / 89,90% | 18,58% / 25,33% | 26 / 7 |
| Dịch vòng hướng mốc | 88,36% / 89,92% | 18,50% / 25,33% | 26 / 7 |
| Trừ trung bình hướng mốc khỏi d rồi chuẩn hóa | 82,31% / 83,23% | 18,02% / 26,02% | 31 / 15 |
| Tráo vị trí r ở sketch và ở mốc trước khi trừ đáp ứng | 59,83% / 59,86% | 17,12% / 20,82% | 112 / 82 |

Tỷ lệ trong bảng có mẫu số riêng cho mỗi phép đo. Nếu giữ mẫu số bằng năng lượng chung ban đầu, trừ đáp ứng mốc làm năng lượng chung tăng 3,94% trên Ext-1 và giảm 10,20% trên Ext-2. Đối chứng trừ trung bình hướng làm giảm 67,95% / 67,63% lượng tuyệt đối nhưng đồng thời làm giảm tổng bình phương biên. Cả hai cách không cải thiện ổn định theo các chỉ số. Không tiếp tục nhánh mốc sang mAP hay TU.

[Công thức mốc](../../../tf_sbir/contrast_reference.py) · [Chạy và đối chiếu](../../../experiments/patch_contrast_subspace/reference.py) · [Ext-1](results/center-sketchy_1.json) · [Ext-2](results/center-sketchy_2.json)

Hai T4 Kaggle, seed 42, CLIP ViT-B/32 đóng băng, không gradient, từng ảnh độc lập. Tất cả 14.179 / 12.694 sketch và 17.100 / 12.552 photo giữ nguyên bản sao. Hạng mẫu dùng trung bình khi hòa và ngưỡng nhỏ hơn 11. Hạng đầu chia đều điểm cho các ảnh cùng đứng đầu. Dùng nhãn và ID cho chẩn đoán sau khi có điểm, các khoảng bootstrap 95% theo lớp trên hai split thăm dò, không hiệu chỉnh cho lựa chọn. Không dùng văn bản trong điểm riêng này.

```powershell
python -m experiments.patch_contrast_subspace.verify
python -m pytest -q tests/test_patch_contrast_subspace.py
```
