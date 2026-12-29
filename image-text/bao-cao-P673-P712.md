# P673–P712 · Vì sao cải thiện nhận diện từ chưa kéo theo cải thiện truy hồi?

## Kết quả đủ số truy vấn

[Đối chứng P376](P376/scores.csv) dùng query tự nhiên trên 49 patch sketch và DD cho photo, CLIP ViT-B/32 đóng băng, 32.875 từ, beta 90. Ext‑1 đạt 76,4422 mAP@all trên 14.179 sketch. Ext‑2 đạt 75,3219 mAP@200 trên 12.694 sketch. So với DD hai phía, chênh +0,1910 và +0,7951. Cả hai khoảng tin cậy 95% đều chứa 0. Chưa đạt mục tiêu hoặc xác lập đóng góp mới.

## Những phát hiện ảnh hưởng đến quyết định nghiên cứu

1. [P696](P695/results696.csv) cho cận trên của đúng một họ thay đổi. Khi chỉ đổi đồng thời các cặp liền kề trong top 32 chênh tối đa 0,1 logit và mỗi từ chỉ đổi một lần, ngay cả cận lạc quan cũng chỉ tăng 0,124 / 0,347 điểm. [P697](P695/results697.csv) cho phép một lần đổi hạng 1 với bất kỳ hạng nào trong 32 từ. Dùng nhãn chọn tốt nhất vẫn chỉ đạt 79,168 trên mẫu Ext‑1. Không mở rộng cận này sang mọi cách dùng text.
2. [P699](P698/parts699.csv) cho thấy 80,09% / 92,19% AP mất nằm ở các sketch đã có ít nhất một từ trong top 32 đạt AP trên 20% khi truy hồi một mình. Dùng nhãn chọn DD hoặc một từ riêng đạt 86,81 / 90,36 trên hai mẫu. [P700](P698/results700.csv) chọn theo AP nửa gallery và đo nửa kia vẫn tăng 10,30 / 14,72 điểm. Đây là cơ hội có điều kiện khi biết lớp và nhãn photo. Không thể chọn từ đó bằng hạng cố định [P703](P698/results703.csv).
3. [P692–693](P692/README.md) cho thấy phần lớn mức tăng khi chuyển bản vẽ yếu về phía bản mạnh cần thông tin của bản vẽ thứ hai. Trong 23,48 điểm tăng ở nhóm chênh AP trên 20 điểm có 21,57 điểm do đưa vào thông tin của bản mạnh. Chỉ bỏ thành phần patch trên toàn bộ 83 lớp tham chiếu tăng 0,17 điểm, CI chứa 0.
4. [P695](P695/results695.csv) tích phân trên các hướng mà patch của sketch hỗ trợ. So DD, chọn từ đơn tốt hơn 0,419 điểm trên những cặp gần hòa nhưng mAP truy hồi giảm 0,419 trên tham chiếu. [P708](P708/results708.csv) chia đều phiếu cho mỗi patch mất 3,514 điểm. Cả hai đều bị loại.
5. [P710](P708/results710.csv) giới hạn mỗi lớp ở một từ đại diện chọn từ 39 sketch khác theo độ phủ và mức tăng AP. Khi cho dùng nhãn để chọn DD hay từ đó nếu có trong top 32, lợi thế là 3,908 / 4,925 điểm. [P712](P708/results712.csv) so cùng từ rơi sau hạng 512 với sketch khác lớp. Tỷ lệ thắng bằng cosine DD là 83,92% / 76,48%. Ghép đối chứng cùng khoảng thứ hạng, tỷ lệ còn 55,62% / 48,60%. Cả hai CI chứa 50%. Chưa có bằng chứng về tín hiệu đủ mạnh để chọn từ này khi chỉ có một sketch.

## Giới hạn và quyết định

Các phân tích trên 83 lớp tham chiếu, trên hai mẫu phát triển và trên toàn tập có điều kiện khác nhau. Mẫu phát triển gồm 1.000 sketch Ext‑1 và 840 sketch Ext‑2. AP theo KD-SBIR, bootstrap cụm lớp 10.000 lần seed 42. P700–P712 có các chẩn đoán chủ động thay tập ảnh hoặc dùng nhãn. Điểm của các đối chứng này không chứng minh khả năng suy luận một ảnh. Không dùng TU.

Loại cách sửa chỉ dựa trên thứ hạng từ, đổi chỗ một lần hoặc xóa không gian patch. Câu hỏi để tiếp tục là liệu hướng cạnh tranh giữa các cấu trúc cục bộ ở lớp trước có phân biệt được các photo mà DD xếp sai ngay trong 50 vị trí đầu. Giữ nguyên điều kiện một sketch và mọi photo trùng. [Nhật ký từng phép thử](tien-do-80.md).
