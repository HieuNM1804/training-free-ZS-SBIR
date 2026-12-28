# P233 · Khi ảnh đúng đã thắng trung bình, AP tăng ở đâu?

14.179 sketch, 17.100 photo, 25 lớp của Ext-1. Nhóm dương gồm các sketch có cosine trung bình ảnh đúng hơn ảnh sai trên 1e−5 ở cả hai trạng thái. Mỗi phần chia cho tổng số sketch, cộng được thành hiệu mAP. Phần sâu tính trên các ID ảnh đúng xếp sau hạng 1.000 trong CLIP gốc. Mỗi truy vấn được xét độc lập.

|Thay đổi|Δ mAP|Sketch dương|Đóng góp nhóm dương|Trong đó sâu|Trong đó biên co|
|---|---:|---:|---:|---:|---:|
|Best202-SketchOn|+5.484|13438|+5.386|+4.782|+1.515|
|DD01-DD11|+9.112|13182|+8.703|+7.196|+3.273|
|DP01-DP11|+7.997|13246|+7.728|+6.342|+2.316|
|NativeQOff-CLIP|+8.759|13089|+8.662|+5.243|-0.275|
|PD01-PD11|+10.264|13170|+10.012|+8.118|+3.081|
|PL-BothL|+7.997|13246|+7.728|+6.342|+2.316|
|PP01-PP11|+9.874|13246|+9.671|+7.700|+3.590|
|ProfileP-Best202|+1.002|13426|+0.892|+0.825|+0.667|
|TextQOff-TextNative|+5.939|13221|+5.872|+4.440|+3.131|

H1 và H2 đạt. Route có phần sâu hơn phần còn lại 4,179 [2,358, 6,466] điểm ở 23/25 lớp. H3 trượt. Trong 13.438 truy vấn dương của Route, 9.115 có biên co nhưng chỉ chiếm +1,515 điểm, thấp hơn 4.323 truy vấn còn lại 2,356 điểm [0,977, 4,066]. Hai cột cuối giao nhau. Không suy ra xác suất sửa từng ảnh cao hơn nếu chưa tính số lượng và dư địa.

Mọi khoảng hạng trong tệp gốc bám ID của CLIP. Không lưu đủ hạng sau nên chưa thể tách AP theo vị trí hiện hành như [kế hoạch](plan.md). Số vào/ra top 200 và CI95 bootstrap ghép lớp, 10.000 lượt seed 42 ở [kết quả](decision.json). PL trùng DP01. Tái lập với check.py từ thư mục chứa ket-qua.
