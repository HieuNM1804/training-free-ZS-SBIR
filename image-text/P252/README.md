# P252 · Chỉ hiệu chỉnh khối lượng lặp ở block đầu

Đã loại theo ngưỡng +1,5 cho cả hai split. Pilot 40 sketch mỗi lớp, toàn bộ gallery, một từ điển. Dùng 10.000 lần bootstrap ghép theo lớp. Đối chứng và từng can thiệp được chấm riêng. Cấu hình chính là `mass`.

| Split | Đường đọc | mAP | Δ so với Route | CI 95% |
|---|---|---:|---:|---:|
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | mass | 76.464 | -0.169 | [-0.970, +0.582] |
| 1 | cls | 76.422 | -0.211 | [-0.373, -0.058] |
| 1 | sham | 76.549 | -0.084 | [-0.691, +0.457] |
| 1 | patch | 76.503 | -0.130 | [-0.982, +0.662] |
| 1 | persist | 73.644 | -2.989 | [-4.827, -1.287] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | mass | 72.712 | -0.229 | [-1.481, +0.972] |
| 2 | cls | 72.924 | -0.017 | [-0.418, +0.420] |
| 2 | sham | 73.609 | +0.668 | [-0.140, +1.488] |
| 2 | patch | 72.789 | -0.152 | [-1.601, +1.223] |
| 2 | persist | 71.798 | -1.143 | [-4.203, +2.154] |

Lịch sử a11fdf2c, content_measure.md đã đo can thiệp 11 block với đầu đọc khác. Đóng góp ở đây là tách đường CLS và patch tại block 1. Không thể coi các patch cùng nội dung ở vị trí khác nhau là vô ích.
