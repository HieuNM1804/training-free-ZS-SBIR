# P708 · Mỗi patch chia một phiếu cho các từ

Chẩn đoán A/B trên 2.656 sketch, đủ 1.328 photo của 83 lớp tham chiếu. Mỗi sketch lấy 32 từ đầu DD. Bỏ hướng toàn ảnh DD và FP khỏi từng patch và từ. Bình phương cosine còn lại, chuẩn hóa mỗi hàng thành một phiếu rồi cộng theo cột. Thử ở cả dạng chỉ chọn một từ và giữ phân bố. Không dùng bản vẽ khác để bỏ phiếu. Đối chứng tráo patch độc lập theo cột giữ nguyên tổng mỗi cột.

So DD 55,134, đạt 51,621 mAP, chênh −3,514 [−4,465, −2,594]. So tổng thô +0,020 [−0,238, 0,320]. So tráo vị trí −0,0001 [−0,223, 0,259]. Chỉ chọn từ nhận nhiều phiếu nhất mất 17,863 điểm so với từ đầu DD. Trượt cả bốn điều kiện. Không suy ra mọi tín hiệu cục bộ đều vô ích. Đặc biệt bình phương đã bỏ dấu.

[Kế hoạch](plan.md) · [Bảng](results708.csv). Chạy p708.py với cache abd614a và abd630 rồi report708.py với P690. Sai số AP trung bình đối chiếu dưới 0,00005 điểm và tối đa 0,060 điểm trên một truy vấn. Bootstrap ghép 83 cụm lớp 10.000 lượt seed 42.

## P709–712 · Một từ đại diện có đủ cho cả lớp?

Chỉ hậu kiểm dùng nhãn trên mẫu phát triển 1.000 / 840 sketch. Từ được chọn từ danh sách của 39 sketch khác cùng lớp, kiểm tra trên sketch còn lại. Chọn theo AP nửa gallery A, kiểm tra trên B rồi đổi vai. Hai chiều của mỗi sketch luôn ở cùng cụm bootstrap. Các từ không phải tên lớp được cấp lúc suy luận.

[P709](results709.csv) chọn theo AP từ đơn, chỉ dùng từ nếu có trong top 32 và nếu thắng DD trên nửa chọn. Mức tăng chỉ 3,448 / 2,715 điểm. [P710](results710.csv) chọn theo tổng lợi thế dương trên 39 bản vẽ để tính cả độ phủ. Mức tăng 3,908 / 4,925 so với 10,300 / 14,724 khi được chọn riêng theo từng truy vấn. Không vượt ngưỡng. Việc biết lớp thật và nhãn gallery khiến tất cả các số này không hợp lệ ở chế độ một sketch.

[P711](results711.csv) khi gỡ ràng buộc phải có mặt trong top 32, nhóm hạng 33–512 đóng góp thêm 5,870 / 7,625 và nhóm sâu hơn đóng góp 9,071 / 7,078 điểm. Chênh giữa hai nhóm có CI chứa 0 ở cả hai mẫu. Không dùng đây làm bằng chứng tăng k sẽ giúp.

[P712](results712.csv) so cùng từ xếp sau hạng 512 với chính từ ấy trên sketch khác lớp. Cosine DD thắng 83,92% / 76,48% trước ghép. Giữ hạng DD giữa hai phía trong tỷ số 1,05 thì còn 55,62% [47,46, 62,82] và 48,60% [41,73, 55,18]. Ghép được 215/253 và 300/315 lượt. FP thắng 59,96% / 54,12%, CI của Ext‑2 chứa 50%. Chưa tìm được tín hiệu cộng thêm ổn định khi đã biết hạng. CI theo lớp truy vấn, điều kiện trên đối chứng cố định. Dùng report709.py đến report712.py theo thứ tự với NPZ P698 và cache abd630.
