# Quan hệ tuyến tính qua toàn gallery làm giảm điểm

[Thiết kế](PREDICTABILITY_PROTOCOL.md) · [Mã](patchstudy/paired_profile.py) · [Ext-1](patchstudy/paired_profile_1.json) · [Ext-2](patchstudy/paired_profile_2.json)

| Quan hệ giữa điểm sketch và photo ứng viên qua các mốc còn lại | Trực tiếp Ext-1 / Ext-2 | Mở rộng 200 ảnh Ext-1 / Ext-2 |
|---|---:|---:|
| FP thông thường | 69,16 / 64,69 | 78,67 / 69,25 |
| FP trừ tâm và chuẩn hóa | 70,82 / 65,94 | 78,92 / 69,11 |
| Quan hệ FP và CLS, loại chính ảnh | 67,81 / 63,16 | 75,67 / 62,43 |
| Quan hệ FP và CLS, giữ chính ảnh | 67,85 / 63,21 | 75,69 / 62,47 |
| Quan hệ FP và FP | 72,55 / 63,17 | 77,28 / 63,97 |
| Tráo ghép FP và CLS | 4,01 / 6,07 | 4,97 / 2,84 |
| FP RGB sang FP đường biên | 37,86 / 54,25 | 69,20 / 52,09 |
| FP đường biên sang FP RGB | 51,15 / 49,84 | 55,50 / 48,88 |

**Dừng phép so qua toàn gallery này.** Dòng FP và CLS bỏ chính ảnh kém cùng nguồn 4,74 điểm ở Ext-1, gần như hòa ở Ext-2. Dù quan hệ ghép ảnh cần thiết để vượt tráo, sau mở rộng vẫn kém mở rộng FP ban đầu 3,00 [0,94, 5,40] và 6,81 [0,85, 12,38] điểm. Giữ lại chính ảnh chỉ thay đổi khoảng 0,05 điểm ở phép trực tiếp.

Nhánh research/paired-view-predictability, giao thức 7f0b8449, mã f4a498b8. Colab A100-SXM4-40GB, training-free.ipynb. Dùng gallery_fp, ce_tokens, ce_native và [shape_bank](SHAPE_RESULTS.md), sau đó chạy python -Bu "$code/paired_profile.py" trong cùng thư mục làm việc. Khối ma trận 384 truy vấn độc lập, phân rã tích qua các mốc thành ma trận 512 × 512, kiểm tra trực tiếp 12 hàng mỗi điều kiện và mỗi split, sai số tối đa dưới 0,000007. Điểm thăm dò trên GPU, seed 42, khoảng 95% bootstrap theo lớp. Không dùng TU-Berlin.
