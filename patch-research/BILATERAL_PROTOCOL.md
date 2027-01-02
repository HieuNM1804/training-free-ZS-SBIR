# Một patch được nhiều patch chọn có báo hiệu ghép sai?

Dùng [đa dạng đích](https://openaccess.thecvf.com/content_cvpr_2017/papers/Talmi_Template_Matching_With_CVPR_2017_paper.pdf) và [khớp hai chiều](https://openaccess.thecvf.com/content_cvpr_2015/papers/Dekel_Best-Buddies_Similarity_for_2015_CVPR_paper.pdf) làm phép đo trên 49×49 cosine FP. Mỗi chiều đếm số đích khác nhau. Đếm thêm cặp chọn nhau. So với việc loại hiệu ứng cộng từng hàng và cột.

Trong 200 hạng đầu FP, ghép mọi cặp liền hạng khác nhãn đúng/sai. Mỗi sketch có hai chiều đảo hạng đóng góp ngang nhau cho mỗi chiều. Hòa tính nửa. Kiểm tra thêm hạng 201–1000. Đo tác dụng bỏ từng patch ở đầu đọc hai phía.

Ưu tiên giả thuyết nếu cận dưới CI95 theo lớp của tỷ lệ phân biệt bằng số đích photo vượt 50% trên cả hai split. [Điều kiện](GOAL.md).
