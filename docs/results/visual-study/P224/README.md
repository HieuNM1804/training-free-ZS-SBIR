# P224 · Khi tăng điểm theo lớp đi cùng tụt hạng ảnh nguồn

Bỏ β cuối ở sketch với CLS qua text tăng 5,939 mAP trên Ext-1. Trong 9.264/14.179 truy vấn có hạng ảnh nguồn trong lớp xấu đi, số ảnh sai vượt nguồn tăng ở 5.658 lượt, không đổi ở 1.717 và giảm ở 1.889. Như vậy hiện tượng tụt hạng không thể chỉ giải thích bằng nhiều ảnh đúng vượt lên. Đây là phân tích sau chấm.

Gọi G và C là hạng KD toàn gallery và trong lớp của ảnh nguồn. G−C đếm các ảnh sai phía trước. Giữ nguyên mọi ảnh và hạng. Mỗi truy vấn có R ảnh đúng. Tín dụng AP của những ảnh đúng khác bằng AP trừ C/(RG). Với nhóm C xấu đi, H1 đo tỷ lệ phần tăng dương của tín dụng này khi G tốt lên. H2 đo tỷ lệ sketch có G−C giảm. H3 đo thay đổi trung bình tín dụng AP trong nhóm đó.

| Cấu hình | C xấu | H1 (%) | H2 (%) | H3 điểm [CI95] |
|---|---:|---:|---:|---:|
|TextQOff-TextNative|9264|33.43|20.39|5.853 [2.963 đến 8.994]|
|NativeQOff-CLIP|6556|48.19|47.01|8.910 [5.954 đến 11.822]|
|Best202-SketchOn|7102|43.26|22.67|5.280 [2.668 đến 8.199]|
|PL-BothL|6762|45.36|26.04|6.792 [3.566 đến 10.445]|
|ProfileP-Best202|7762|41.97|14.74|0.860 [-0.032 đến 1.664]|

Với CLS qua text, H1 và H2 trượt, H3 đạt ở 19 lớp dương. Tính đều theo nguồn cho H3 bằng 5,785. Bỏ từng lớp, H3 theo truy vấn còn 5,238 đến 6,444. Nhóm chọn theo kết quả, chưa tách được nguyên nhân. Không suy ra thay đổi trên cùng cá thể sẽ lặp lại với một sketch khác.

Tính trên mọi truy vấn, ProfileP hơn Best202 1,002 mAP [0,175 đến 1,765] nhưng ảnh nguồn thắng một ảnh cùng lớp ít hơn 1,919 điểm % [−3,389 đến −0,702]. Chỉ 7/25 lớp có hiệu tỷ lệ thắng dương. Hạng ảnh nguồn trong lớp trung bình xấu đi 13,24 vị trí, còn hạng toàn gallery tốt lên 46,65 vị trí. Khác biệt là do số ảnh sai trước nguồn giảm trung bình 59,89. Cả ba số đều dùng hạng KD kể cả phá hòa. Phép đo thắng trong lớp tính nửa cho hòa. Đây là so sánh thăm dò giữa hai cấu hình từng được chấm trong [P208](../P208/README.md).

Bootstrap lớp 10.000 lần seed 42. Đối chiếu SHA, ID, gallery và mọi hàng trùng tên. Lần kiểm đầu so nhầm vị trí cột, đã bác và sửa trước khi lưu số liệu. Tái lập bằng check.py từ thư mục chứa ket-qua với các đoạn P205, P207, P208. [Khóa](plan.md) · [Kết quả](decision.json).
