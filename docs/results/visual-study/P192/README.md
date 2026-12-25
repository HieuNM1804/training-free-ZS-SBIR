# P192 · Cùng số cặp sửa, khác số cặp làm hỏng ở key và value

**Loại phép bỏ tích hai thay đổi.** Trên Ext‑1 đã khảo sát, 14.179 sketch, 17.100 photo, CLIP ViT-B/32 đóng băng, chỉ RGB, một sketch, cosine, giữ trùng. CI95 bootstrap ghép 25 lớp 10.000 lượt. [Khóa](plan.md) · [Tiền lệ](sources.md) · [Bảng](metrics.csv).

|Đầu đọc|mAP@all|mAP@200|
|---|---:|---:|
|CLIP gốc|30,161|42,341|
|M chỉ thêm trung bình MLP 11|64,136|75,768|
|K khôi phục biến thiên ở key|68,273|78,219|
|V khôi phục biến thiên ở value|65,499|75,546|
|FP đầy đủ|69,159|77,421|
|Psham|70,353|78,495|
|Bỏ tích ở sketch|68,698|77,128|
|Bỏ tích ở photo|69,378|77,900|
|Bỏ tích hai phía|68,967|77,677|

So Psham giảm 1,385 [−2,164, −0,597]. Sửa 1.496.179.830 cặp, làm sai 1.917.178.173 cặp. 380.763 ảnh đúng vào và 407.329 ra top 200. H1 đạt, H2 và H3 trượt. So FP sửa ròng 94.007.822 cặp nhưng sau hạng 1.000 theo FP đã đóng góp +122.355.047, hai vùng trước đều âm. Không dùng kết quả để tinh chỉnh. [Chênh lệch](paired.json) · [Phân rã](geometry.json).

K hơn V 2,775 [1,313, 4,358]. So M, K sửa 2,133 tỷ cặp và V sửa 2,134 tỷ. Phân tích sau chấm cho thấy V làm sai thêm 87.452 cặp mỗi sketch [59.895, 117.885], cùng dấu 25 lớp. Ít nhất 46,09% cặp K sửa không được V sửa. Cận từ giao các thay đổi thứ tự nhị phân trên từng sketch. Cần khớp góc để kiểm tra nhiễu do độ lớn. [Cận](result.json).

Đã khớp P115 và M của P191 theo ID và 142 phần với hai bảng gốc. Đảo gallery sai khác tối đa 2,22×10⁻¹⁶ ở chỉ số, không đổi top 100, 200, 512. Chạy finish.py, audit.py, inversions.py và overlap.py ở workspace có bằng chứng P91, P115, P191, P192. [Kiểm tra](validation.json).
