# WaffleCLIP: nguồn tăng điểm khác nhau giữa hai split

Đã đo đầy đủ 14.179/12.694 sketch với toàn gallery, Kaggle offline hai T4, frozen CLIP ViT-B/32, không gradient/training. Từ điển và ngân hàng mô tả từ ngẫu nhiên được giữ đúng checksum của bản prior art đã chốt. Đây là phân tích, không phải method mới.

| Phép đổi ngân hàng text | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Chỉ phía sketch | +0,111 | +0,580 |
| Chỉ phía gallery | +0,465 | -0,003 |
| Cả hai phía | +0,564 | +0,548 |
| Tương tác: cả hai trừ hai hiệu ứng riêng | -0,011 | -0,029 |

Ext-1 hưởng lợi chủ yếu từ thay đổi gallery, Ext-2 từ phía sketch. Vì vậy chưa có bằng chứng rằng một nguyên nhân cross-domain duy nhất giải thích mức tăng của WaffleCLIP. Khoảng bootstrap macro theo lớp của hiệu ứng phía sketch chứa 0 trên cả hai split. Hiệu ứng gallery Ext-1 có khoảng [0,161; 0,761] điểm; Ext-2 chứa 0. Đây là các lớp đã được dùng nhiều lần để nghiên cứu, không phải tập kiểm định mới.

Khoảng 14% sketch thay đổi danh từ đứng đầu. Phần lớn truy vấn giữ nguyên danh từ đứng đầu vẫn có thay đổi AP; không được đồng nhất cải thiện mAP với sửa tên lớp. Phân nhóm theo AP thấp/cao dùng nhãn sau khi tính thứ hạng, chỉ phục vụ mô tả.

## Trần của bộ chọn bốn phương án cố định

Với mỗi query, lấy AP lớn nhất trong baseline, query-only, gallery-only và cả hai. Oracle có dùng nhãn cho mAP 77,112/75,775, tức tăng **+1,763/+3,089**. Mọi bộ chọn một trong bốn phương án này đều bị chặn trên bởi oracle theo từng query. Do đó một bộ chọn không thể đạt +4–5 mAP trên hai split đầy đủ với đúng bốn bộ đọc này.

Giới hạn này không áp dụng cho ngân hàng mô tả mới, kết hợp thứ hạng, embedding mới hoặc thuật toán khác. Không diễn giải thành bất khả thi của mọi phương pháp prompt. Không dùng oracle làm thuật toán triển khai.

Đã kiểm chứng thứ tự IDs, số query đầy đủ, checksum nguồn/tensor, công thức tương tác, và bất đẳng thức oracle lớn hơn hoặc bằng từng bộ đọc. [Kiểm chứng](results/waffle-error-attribution/remote-snapshot/verification.json) · [Mã chạy](../research/waffle_attribution/run.py). Archive SHA-256: `338e2be734c0b5b9a9e9314dab7d5e7f04c599d50ca8fe8ae9f05bf0efc6a067`.

Quyết định: giữ WaffleCLIP-SBIR làm prior art novelty thấp; không phát triển bộ chọn bốn nhánh này thành contribution. Mục tiêu method mới và tăng 4–5 mAP vẫn chưa đạt.
