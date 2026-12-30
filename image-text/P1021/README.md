# P1021 · Chênh lệch sau tách patch có phụ thuộc cutoff?

Đọc lại hai cutoff KD trên cùng kết quả P1018, khớp P1020. Mẫu P930. Tính AP của từng nhánh rồi mô tả trung bình hai AP. Không gộp điểm truy hồi. Các hàng avg, size25, size24 là xen kẽ trừ ngẫu nhiên. Hai hàng cuối so trung bình xen kẽ với P376 và DD. CI 95% ghép lớp 10.000 lần seed 42.

| Ext | Đối chứng | @all | @200 | Chênh @200 trừ @all |
|---|---|---:|---:|---:|
| 1 | avg | -3.564 [-5.697, -1.563] | -3.716 [-6.220, -1.379] | -0.152 [-0.964, 0.636] |
| 1 | size25 | +1.049 [-2.934, 4.596] | +0.306 [-4.113, 4.513] | -0.743 [-2.071, 0.491] |
| 1 | size24 | -8.176 [-10.855, -5.468] | -7.737 [-10.815, -4.445] | +0.439 [-0.937, 1.819] |
| 1 | vsP376 | -36.982 [-40.819, -33.232] | -39.694 [-44.579, -34.793] | -2.712 [-5.273, -0.350] |
| 1 | vsDD | -37.166 [-41.087, -33.293] | -39.152 [-44.037, -34.218] | -1.985 [-4.305, 0.227] |
| 2 | avg | -2.408 [-4.442, -0.317] | -2.754 [-5.642, 0.223] | -0.346 [-1.515, 0.886] |
| 2 | size25 | +0.712 [-1.843, 3.239] | +1.037 [-2.765, 4.838] | +0.326 [-1.126, 1.906] |
| 2 | size24 | -5.527 [-8.170, -2.989] | -6.545 [-9.906, -3.278] | -1.018 [-2.339, 0.320] |
| 2 | vsP376 | -28.708 [-34.709, -22.846] | -32.167 [-38.561, -25.819] | -3.459 [-5.161, -1.856] |
| 2 | vsDD | -28.424 [-34.524, -22.433] | -31.865 [-38.312, -25.469] | -3.441 [-5.259, -1.682] |

Không có bằng chứng chênh lệch trung bình đổi theo cutoff. Phần giảm tập trung ở nhóm 24, trong khi hiệu ứng ở nhóm 25 có CI chứa 0. Chỉ có một cách chia ngẫu nhiên, mỗi bên giữ nội dung khác nhau. Không quy cho kích thước hoặc tác động hình học. Khác P937 ở chỗ đo AP của từng nhánh với CLS riêng. Không có đề xuất cải thiện điểm. [Thiết kế](plan.md) · [Bảng](effects1021.csv). Chạy report1021.py, không tốn GPU thêm.
