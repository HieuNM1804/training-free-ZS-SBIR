# Tỷ số xác suất trùng từ không vượt ảnh trắng

[Giao thức e79ad75b](INK_LIKELIHOOD_PROTOCOL.md) · [Mã 1d1f717e](patchstudy/ink_likelihood.py) · [Ext-1](patchstudy/ink_likelihood_1.json) · [Ext-2](patchstudy/ink_likelihood_2.json)

**Dừng hiệu chỉnh bằng mẫu số giữ lượng mực và xóa vị trí.** So với P376, chênh −2,07 [−3,02, −1,10] / +0,20 [−1,63, 2,06]. So với ảnh trắng giữ vị trí, −0,24 [−1,24, 0,78] / −0,20 [−1,96, 1,58]. So với FP, +5,21 [2,54, 7,81] / +10,83 [6,12, 15,91]. Mốc điểm được vượt nhờ đối chứng đã mạnh từ trước.

| Mẫu dùng cho mẫu số, trừ các mốc | Ext-1 mAP@all | Trắng 200 (%) | Ext-2 mAP@200 | Trắng 200 (%) |
|---|---:|---:|---:|---:|
| FP | 69,16 | 3,51 | 64,69 | 2,60 |
| P376 | 76,44 | 7,03 | 75,32 | 5,29 |
| Mực mỗi ô, vị trí trung bình | 74,37 | 6,56 | 75,53 | 4,67 |
| Giữ nét, vị trí trung bình | 71,54 | 8,33 | 70,23 | 7,02 |
| Giữ vị trí và mực mỗi ô | 74,65 | 7,41 | 75,35 | 5,16 |
| Ảnh màu trung bình toàn sketch | 74,18 | 6,62 | 75,74 | 4,36 |
| Ảnh trắng, vị trí gốc | 74,62 | 7,08 | 75,72 | 4,92 |
| Ảnh trắng, vị trí trung bình | 73,74 | 6,31 | 73,84 | 4,72 |
| Chia hai phân bố trước khi so photo | 75,16 | 6,92 | 74,32 | 4,45 |
| Cộng thay vì trừ log điểm mẫu đối chứng | 75,67 | 6,99 | 73,28 | 5,21 |

Hạng ảnh đúng đầu tiên trung bình là 87,13 / 33,84 so với 74,09 / 38,08 của P376. Thay đổi tỷ lệ trắng so với P376 là −0,47 [−1,25, 0,33] / −0,61 [−1,31, 0,13] điểm phần trăm. Kiểm tra khớp giữa chia phân bố rồi chuẩn hóa và trừ logit trước softmax có sai số log điểm dưới 10⁻⁹. Mức ủng hộ của hiệu điểm trên nhóm cặp hẹp ở [thử nghiệm trước](DIRECT_ARRANGEMENT_RESULTS.md) không chuyển thành mức tăng AP toàn tập.

Nhánh research/direct-ink-likelihood. Sau arrange_encode.py chạy ink_likelihood.py qua training-free.ipynb trên A100-SXM4-40GB. 10 worker nạp ảnh cho phép tính màu trung bình. Lô 512 khi chấm, seed 42 phá hòa. Khoảng 95% ghép theo lớp 10.000 lần, chưa hiệu chỉnh nhiều phép thử. Hai split đã dùng phát triển, không dùng TU-Berlin.
