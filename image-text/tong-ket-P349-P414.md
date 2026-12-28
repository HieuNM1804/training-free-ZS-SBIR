# Tình trạng mục tiêu sau P414

Mục tiêu vẫn mở. Chưa có đóng góp mới đạt 80 ở cả hai split. Chỉ sửa sketch, giữ photo DD và dot. Hai split Sketchy dùng phát triển. TU-Berlin vẫn khóa.

## Đối chứng toàn tập P376

|Tập|Số sketch|DD|Query tự nhiên 49 patch|Δ và CI 95%|Còn thiếu|
|---|---:|---:|---:|---:|---:|
|Ext-1 @all|14179|76.251190|76.442223|+0.191 [-0.634, 1.067]|3.558|
|Ext-2 @200|12694|74.526757|75.321896|+0.795 [-0.673, 2.177]|4.678|

[P376](P376/README.md) dùng đối chứng kế thừa, cùng CLIP và một từ điển. Hai CI đều chứa 0. Tái tính từ AP từng sketch, bootstrap ghép theo lớp 10.000 lần, seed 42.

## Các kết quả làm thay đổi hướng nghiên cứu

- [P406](P406/README.md) cho phép chọn theo nhãn đầu ra tốt nhất trong bốn cách đọc đã đo. Trần Ext-1 chỉ 79,259. Không suy rộng sang biểu diễn mới.
- [P404](P404/README.md) cho thấy tên đúng ngoài 32 vẫn có ích. Phân rã dùng nhãn, chỉ để chẩn đoán.
- [P409](P409/README.md) cho thấy bỏ đáp ứng vuông góc của MLP ở block 11 làm mất điểm trên cả hai mẫu.
- [P414](P414/README.md) thêm ròng 47 / 69 lượt trúng top 32 nhưng giảm 4,055 / 0,732 mAP trên mẫu. Loại.

Đã kiểm tra 866 tệp theo manifest từ P349 tới P414. [Nhật ký](tien-do-80.md).
