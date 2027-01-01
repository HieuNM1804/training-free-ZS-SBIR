# Vị trí trắng bên trong hình có giá trị truy hồi cao hơn không?

[Thiết kế](ENCLOSURE_PROTOCOL.md) · [Mã hình học và CLIP](patchstudy/enclosure.py) · [Mã chấm](patchstudy/enclosure_grade.py) · [Ext-1](patchstudy/enclosure_grade_1.json) · [Ext-2](patchstudy/enclosure_grade_2.json)

**Độ kín dự báo AP của ô trắng ngay cả khi ghép theo khoảng cách tới tâm.** Nhóm này chỉ chiếm 1.515/14.179 và 1.321/12.694 sketch. Có thể độ kín tương quan với khoảng cách tới nét hoặc độ gần FP. Vai trò của CLS trong hiệu ứng chưa rõ.

| Ô kín hơn có đại lượng lớn hơn (%) | Ext-1 | Ext-2 |
|---|---:|---:|
| AP, mọi cặp trắng khác độ kín | 89,55 [86,70, 91,81] | 88,03 [81,86, 92,08] |
| AP, cùng bán kính từ tâm lưới | 76,77 [73,25, 80,16] | 76,15 [68,91, 82,06] |
| Cosine với FP, cùng bán kính | 83,21 [80,55, 85,84] | 83,41 [78,83, 87,55] |
| Hiệu AP khi phục hồi CLS, cùng bán kính | 58,62 [54,58, 62,94] | 50,59 [47,99, 52,77] |

Ở mỗi sketch, lấy trung bình các cặp đủ điều kiện, khi hòa tính nửa điểm. Có 5.120 và 4.641 cặp sau ghép bán kính, chưa ghép khoảng cách tới mực hoặc cosine FP. Hiệu CLS tính trên [bốn can thiệp đã đo](CONDITIONAL_RESULTS.md), so 11 với 00. Không giữ cách giải thích chỉ dựa vào CLS.

## Can thiệp đầu vào

| Cách đọc | Trực tiếp Ext-1 / Ext-2 | Sau mở rộng Ext-1 / Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 / 64,69 | 78,92 / 69,11 |
| Tô theo độ kín liên tục | 67,89 / 66,26 | 79,40 / 71,79 |
| Chỉ tô vùng khép kín | 67,33 / 65,12 | 78,75 / 70,56 |
| Tráo lượng tô trong từng vành tròn | 64,62 / 62,74 | 75,12 / 67,80 |
| Dồn phần tô vào vùng sát nét | 51,08 / 47,50 | 58,62 / 50,34 |

Mở rộng lấy 200 ảnh gần nhất theo cosine giữa FP của sketch và FP photo đã trừ cùng trung bình gallery và chuẩn hóa lại hai phía. Dùng tâm của 200 vector photo đó để xếp hạng toàn tập. Khi mở rộng, tô theo độ kín vượt tô kín tuyệt đối +0,66 [0,18, 1,21] / +1,24 [0,30, 2,17] và vượt tráo vành tròn +4,29 [1,96, 6,75] / +3,99 [0,99, 7,12]. Tuy nhiên so với giữ nguyên ảnh, chênh chỉ +0,48 [−1,32, 2,52] / +2,68 [−0,61, 6,08]. Hai đối chứng cùng lượng mực có thể làm ảnh bị nhiễu hoặc che mất cấu trúc. Chưa thể quy mức tăng tổng thể +10,24 / +7,10 so với FP cho việc tô hình. Mức tăng riêng cần kiểm tra thêm.

## Tái lập

Nhánh research/sketch-enclosure từ 1a409a4d. Giao thức 8e845e23, mã hóa 53faae2e, chấm e35f7d0d. Colab A100-SXM4-40GB, 10 worker CPU và CUDA Graph cho bốn biến đổi của cùng sketch. Dùng [gallery_fp, ce_tokens, cond_encode và cond_grade](CONDITIONAL_RESULTS.md) cùng scikit-image 0.25.2, OpenCV 4.14.0. Chạy enclosure rồi enclosure_grade theo cùng quy ước log. [Bản ghi 1](patchstudy/enclosure_1.json) và [bản ghi 2](patchstudy/enclosure_2.json) xác nhận 54 kiểm tra theo ngưỡng liên thông và mã băm pixel gốc. So bốn bản của sketch đầu ở mỗi split với mã hóa riêng, sai khác tối đa dưới 0,0000005. Lượng mực ở hai đối chứng giữ chính xác bằng bản tô liên tục, chỉ tráo trên pixel trắng hoàn toàn. Đây là điểm GPU thăm dò trên tập phát triển, khoảng 95% bootstrap theo lớp 10.000 lượt seed 42. TU-Berlin chưa dùng.
