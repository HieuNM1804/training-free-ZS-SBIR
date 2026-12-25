# P183 · Hơn 71% phần mất AP còn lại khi cho phép chọn riêng từng sketch bằng đáp án

Đối chiếu 2.982 tệp của 21 lần chấm Ext‑1, 353 hàng kể cả các đối chứng giả, 216 cột AP khác nhau theo byte. Cùng 14.179 ID, 25 lớp, 2.500 nguồn và gallery 17.100 photo. Cực đại theo nhóm cần biết đáp án. Bảng này chỉ chẩn đoán sau chấm và không phải một hệ thống truy hồi.

|Cho phép chọn một hàng|Tất cả|P115 và P182|
|---|---:|---:|
|Cố định Psham|70,353|70,353|
|Riêng từng lớp|74,356|72,739|
|Riêng từng ảnh nguồn|76,119|73,591|
|Riêng từng bản vẽ|78,824|74,820|

So với Psham, chọn bằng nhãn theo bản vẽ có thể tăng 8,472 [6,892, 10,267] điểm. Trong đó 31,93% cần đổi hàng giữa các bản vẽ cùng nguồn. Vẫn mất 21,176 điểm, tức 71,43% [67,39, 75,23] phần mất của Psham. Với 2.291 sketch, mọi AP đều dưới 50. Nhóm này chiếm 56,22% [49,38, 63,18] tổng phần còn mất. H1 và H3 đạt. H2 và H4 trượt. CI95 theo 25 lớp ghép 10.000 lần seed 42, trên tập hữu hạn đã khảo sát.

AP thấp chưa chứng minh các cặp đảo hạng trùng nhau. Kiểm tra tiếp trên cùng bộ ba sau khi chấm. Dùng audit.py từ workspace có kho kết quả nội bộ rồi check.py với agg.npz. [Khóa](plan.md) · [Nguồn](source.json) · [Số liệu](decision.json)
