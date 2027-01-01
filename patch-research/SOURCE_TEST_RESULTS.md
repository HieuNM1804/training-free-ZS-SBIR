# FP giữ một phần thông tin về cá thể và tìm lại được ảnh khác cùng lớp

[Thiết kế 1f02dfb3](SOURCE_TEST_PROTOCOL.md) · [Đối chứng bản gần trùng 80685bf3](SOURCE_TEST_ADDENDUM.md) · [Mã f2f8db80](patchstudy/source_test.py) · [Ext-1](patchstudy/source_test_1.json) · [Ext-2](patchstudy/source_test_2.json)

Trong 217 / 161 trường hợp FP vượt phân vị 95% số trúng ngẫu nhiên ở top 200 còn P376 không có ảnh đúng nào, chỉ 41 / 36 có chính ảnh nguồn trong top 200. **Sau khi không tính ảnh nguồn và ảnh gần trùng vào số lượt trúng, 217 / 160 vẫn vượt ngưỡng ban đầu.** Chỉ đếm các photo mở rộng có tên bắt đầu bằng ext_ trong 200 vị trí cũ, còn 182 / 117 lượt vượt mốc. Hai quan sát này cho thấy FP tìm được nhiều cá thể khác cùng lớp ở một phần truy vấn khó.

## Phân biệt cá thể trong một lớp đã biết

Xét ID ảnh nguồn giữa 100 ID nguồn cùng lớp sau khi đã xếp hạng đầy đủ. R@1 kỳ vọng ngẫu nhiên bằng 1%. Dùng nhãn để tính thống kê hậu kiểm. Bảng cho tỷ lệ phần trăm trên 14.179 / 12.694 sketch, cùng thứ tự phá hòa với [phép phân rã FP–P376](DIRECT_GAP_RESULTS.md).

| Sketch × photo | Cách so | R@1 Ext-1 | R@1 Ext-2 | R@10 Ext-1 | R@10 Ext-2 |
|---|---|---:|---:|---:|---:|
| FP × FP | Cosine | 3,435 | 3,584 | 21,14 | 22,04 |
| Q × FP | Cosine | 2,842 | 2,726 | 18,15 | 19,39 |
| FP × B | Cosine | 3,364 | 3,332 | 20,27 | 21,62 |
| Q × B | Cosine | 2,715 | 2,789 | 17,85 | 19,03 |
| FP × FP | Qua từ | 1,791 | 1,946 | 14,09 | 14,01 |
| Q × FP | Qua từ | 1,664 | 1,828 | 14,09 | 14,38 |
| FP × B | Qua từ | 1,552 | 1,733 | 13,32 | 13,64 |
| Q × B | Qua từ P376 | 1,784 | 1,875 | 14,28 | 13,90 |

FP trừ P376 cho R@1 trong lớp +1,65 [1,24, 2,08] / +1,71 [1,14, 2,32] điểm phần trăm. Cho mỗi nguồn một phiếu, chênh +1,71 [1,27, 2,16] / +1,78 [1,20, 2,42]. Trung bình sáu thứ tự đổi từ FP sang P376, chuyển sang so qua từ làm mất 1,36 [1,06, 1,67] / 1,27 [0,88, 1,70] điểm phần trăm. Đổi đầu đọc sketch mất 0,25 / 0,35 và đổi đầu đọc photo mất 0,05 / 0,09. Các hiệu ứng là phân bổ theo thứ tự thay đổi, có tương tác giữa ba yếu tố.

Trên toàn gallery, FP có R@1 theo ID nguồn 0,473% / 0,528%, khớp 67 / 67 lượt trong [P1124](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1124/README.md). P376 đạt 0,141% / 0,142%. R@1 trong lớp của cả hai còn thấp. Đây là thông tin về hạng của ảnh cụ thể, chưa phải cơ chế tăng mAP theo lớp.

## Kiểm tra ngược và bản gần trùng

| Phía có nhiều ảnh đúng khi bên kia trắng | Số sketch | Có ảnh nguồn | Vượt mốc sau khi bỏ MAE ≤5 | Sau khi bỏ MAE ≤10 | Chỉ đếm ext_ |
|---|---:|---:|---:|---:|---:|
| FP Ext-1 | 217 | 41 | 217 | 217 | 182 |
| FP Ext-2 | 161 | 36 | 160 | 160 | 117 |
| P376 Ext-1 | 51 | 8 | 51 | 51 | 39 |
| P376 Ext-2 | 91 | 17 | 91 | 91 | 80 |

Kiểm đủ 2.500 / 2.100 ảnh nguồn và mọi ảnh cùng lớp. Không có bản thứ hai trùng SHA-256 của RGB giải mã với ảnh nguồn. Có 2.476 / 2.086 ID có ít nhất một ảnh khác cùng lớp cách tối đa 5 mức RGB trung bình, 2.499 / 2.099 với ngưỡng 10. Dùng cận dưới từ trung bình từng khối 16 × 16 theo bất đẳng thức tam giác rồi đo chính xác với mọi cặp có thể qua ngưỡng. Không xác nhận quan hệ nguồn chỉ qua sai số pixel. Các phép bỏ ở bảng trên chỉ đếm lại số trúng trên danh sách 200 giữ nguyên, không xếp lại hoặc thay mẫu số ngưỡng. Chiều ngược cũng có thể khôi phục nhiều ảnh. Chưa thể suy ra khả năng phát hiện nhóm cần sửa khi không biết nhãn.

Chạy training-free.ipynb, A100, 10 worker giải mã, seed 42, bootstrap theo lớp 10.000 lần. Mọi liên kết và tính khoảng cách RGB giữa các file xảy ra sau khi chốt 8 bảng xếp hạng. Các mAP, P@K, tỷ lệ trắng và hạng đầu theo lớp trong metrics khớp mốc. summary ghi hạng nguồn trong lớp, R@1 và R@10 trong lớp, hạng nguồn toàn gallery, R@1 và R@200 toàn gallery, số đúng, số đúng trừ bản trùng SHA, trừ MAE ≤5, trừ MAE ≤10 và chỉ đếm ext_. attribution lần lượt theo sketch, photo, phép so. Không mở TU-Berlin.
