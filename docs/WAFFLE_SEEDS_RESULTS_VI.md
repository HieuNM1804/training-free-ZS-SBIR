# WaffleCLIP-SBIR qua năm seed: lợi ích nhỏ, có dao động

Đối chứng prior art novelty thấp, không chọn seed tốt nhất. Chạy toàn bộ số học trên Kaggle offline, CLIP ViT-B/32 đóng băng, không gradient/training. Giữ 15 mô tả từ, 601 khái niệm, cùng 768 query seed 42 và full gallery mỗi split. Chỉ seed sinh mô tả thay đổi.

| Seed mô tả | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| 7 | +1,028 | +1,011 |
| 19 | +0,610 | +0,981 |
| 42 | +0,614 | +0,726 |
| 73 | +0,417 | +0,074 |
| 101 | +0,770 | +0,710 |
| Trung bình năm seed | **+0,688** | **+0,700** |

Độ lệch chuẩn giữa seed là 0,228/0,377 điểm. Cả năm draw tăng điểm trên mẫu đã xét, nhưng hiệu quả khác nhau đáng kể. Không xem năm seed như năm dataset độc lập, không chọn seed 7 làm method mới và không dùng bảng này để thay kết quả full đã khóa trước TU.

Đã đối chiếu 10 hàng AP/precision/delta với tensor từng query, checksum ngân hàng và nguồn. Mô tả được dùng chung giữa hai miền; SHA-256 tham số CLIP trước/sau inference trùng nhau. Seed 42 tái hiện đúng kết quả pilot trước.

Kết luận: mức tăng nhỏ của prior art không chỉ xuất hiện ở một seed trong năm seed đã đo. Kết quả vẫn không đạt mục tiêu +4–5 mAP, không cung cấp novelty mới và không chứng minh khả năng tổng quát hóa ngoài các query đã dùng nhiều lần. Không chạy TU hoặc full sweep để chọn seed.

[Protocol](WAFFLE_SEEDS_PROTOCOL.md) · [Kiểm chứng](results/waffle-seed-robustness/remote-snapshot/verification.json). Archive SHA-256: `0a8140521113c2270c2759f9144f377ba04a4e6d7cd327834e475b26c1547c16`.
