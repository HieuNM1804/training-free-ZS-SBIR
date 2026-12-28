# P250 · Nghiêng attention theo từ

Đã loại theo ngưỡng +1,5 cho cả hai split. Pilot 40 sketch mỗi lớp, toàn bộ gallery, một từ điển. Dùng 10.000 lần bootstrap ghép theo lớp. Đối chứng và từng can thiệp được chấm riêng. Cấu hình chính là `tilt`.

| Split | Đường đọc | mAP | Δ so với Route | CI 95% |
|---|---|---:|---:|---:|
| 1 | Route | 76.633 | +0.000 | [+0.000, +0.000] |
| 1 | tilt | 76.418 | -0.216 | [-1.339, +0.949] |
| 1 | reverse | 66.152 | -10.481 | [-13.927, -7.071] |
| 1 | sham | 76.907 | +0.274 | [-1.185, +1.818] |
| 1 | variance | 75.187 | -1.447 | [-2.877, +0.058] |
| 1 | matched | 76.340 | -0.293 | [-1.432, +0.895] |
| 2 | Route | 72.941 | +0.000 | [+0.000, +0.000] |
| 2 | tilt | 70.500 | -2.441 | [-5.849, +0.423] |
| 2 | reverse | 66.265 | -6.676 | [-11.106, -1.790] |
| 2 | sham | 69.749 | -3.192 | [-7.546, +0.096] |
| 2 | variance | 67.852 | -5.089 | [-9.280, -1.788] |
| 2 | matched | 70.263 | -2.678 | [-6.076, +0.164] |

Nghiêng theo từ không phục hồi được hạng. Điều này không loại trừ tiềm năng của cấu trúc cục bộ.
