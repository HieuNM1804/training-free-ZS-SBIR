# P609–P611 · Lỗi xếp hạng gắn với ảnh nguồn

DD tái lập 76,251 mAP@all Ext‑1 và 74,527 mAP@200 Ext‑2. Liên kết ảnh nguồn chỉ dùng sau khi chấm. Mọi ảnh trùng vẫn được giữ. P609 lấy 256 cặp đảo nghiêm ngặt có hoàn lại theo mức thiệt hại AP, seed 42 và 2026. Xác suất sửa đúng cặp của bạn cùng nguồn thấp hơn nguồn khác cùng lớp 9,25 và 7,64 điểm phần trăm. Phần tổn thất đo được là 99,62% và 78,91%. [Bảng](effects.csv). P610 đo riêng [nhóm không có ảnh đúng trong top 200](nohit610.csv).

P611 ghép theo AP@all trên cả hai tập, seed 42. Với mỗi bạn vẽ cùng nguồn, chọn ba bản vẽ thuộc các nguồn khác nhau, cùng lớp và lệch không quá một điểm AP. Dùng nguồn thứ tư thay thế khi trùng ảnh đích. Mẫu cặp được lấy lại, cùng phân phối như P609, khác chuỗi số ngẫu nhiên. Với mỗi truy vấn có đối chứng, tính tỷ lệ sửa đúng, sau đó trọng số theo phần AP mất do đảo hạng. Kết quả [theo split](paired611.csv).

| Split | Truy vấn ghép được | Cùng nguồn | Khác nguồn | Chênh lệch và CI 95% |
|---|---:|---:|---:|---:|
| Ext‑1 | 14.164 | 71,07% | 74,07% | −3,00 [−3,88, −2,18] |
| Ext‑2 | 12.688 | 61,53% | 64,93% | −3,41 [−4,14, −2,62] |

Chiều âm giữ trên 25/25 và 21/21 lớp. CI bootstrap 10.000 lượt theo lớp, seed 42, có điều kiện trên mẫu. AP là biến sau chấm. Đây là bằng chứng về tương quan lỗi, không xác định nguyên nhân và không phải mức tăng mAP. Thử tiếp liệu một cơ chế có thể tách tín hiệu riêng của nguồn khỏi tín hiệu chuyển giữa các vật thể.

Dùng score609 rồi assess609v sau khi tệp điểm ghi xong và ap611 trên Kaggle offline. Bản assess609 dừng vì đọc sớm. Tái lập bảng bằng report609.py, nohit610.py, matched611.py cùng P291 và P376. Xem evidence.json.

## P613 · Có phải một vài ảnh nguồn chi phối kết quả?

Không thấy dấu hiệu đó trong đối chứng này. Giữ phép ghép AP@all P611, tính trung bình theo thiệt hại AP trong từng nguồn, rồi cho mỗi nguồn cùng trọng số. Bản vẽ cùng nguồn có tỷ lệ sửa cặp xếp sai thấp hơn đối chứng khác nguồn cùng lớp 2,03 [1,49, 2,69] điểm phần trăm ở Ext‑1 và 2,80 [2,00, 3,74] ở Ext‑2. Chênh âm ở 25/25 và 21/21 lớp, 1.696/2.499 và 1.544/2.100 nguồn. Kết quả mô tả có điều kiện trên AP. Không dùng quan hệ nguồn để suy luận. [Bảng](equal_source613.csv) · [Mã](source613.py).
