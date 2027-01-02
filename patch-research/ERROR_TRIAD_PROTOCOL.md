# Chọn hướng tiếp bằng việc phân bổ phần mAP còn mất

[Đổi cách tách từ](SPELLING_RESULTS.md) làm nhiều tên rời top 32 hơn số quay lại. [P1113](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P1113/README.md) từng phân nhóm sketch và photo nguồn theo quyết định tên trên mẫu. [P977](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P977/README.md) phân phần mất cho lớp ảnh sai. Ta cần biết khi **chính một ảnh sai vượt một ảnh đúng**, sketch thiên về tên nào, ảnh đúng và ảnh sai có tự phân biệt được hai tên trên cùng lỗi đó hay không. Đo toàn tập trên ba bảng cố định. Đây là chẩn đoán có nhãn sau xếp hạng, không làm thay đổi điểm.

## Phân bổ chính xác

Xét sketch lớp y, một photo đúng ở hạng r và một photo sai lớp c đứng trước. Với H là số ảnh đúng ở độ sâu chấm, mỗi cặp đảo này đóng góp 100/(rH) vào phần thiếu của AP so với 100. H=0 đóng góp riêng 100 điểm trắng, không quy về cặp. Nếu y hoặc c không có ID đơn trong bảng P376, đưa vào nhóm thiếu tên. Với các cặp còn lại, chia thành tám nhóm bằng ba quyết định độc lập chỉ giữa hai tên y và c.

- S bằng 1 khi sketch thích y hơn c.
- P bằng 1 khi photo đúng thích y hơn c.
- N bằng 1 khi photo sai thích c hơn y.

So bằng phân bố Q và B của P376. Với bảng hai bản, sketch dùng chính trung bình hai phân bố. Với bảng FP cosine, chấm FP cosine thuần, sau đó dùng Q và B như một thước đo phụ chung để phân nhóm. Khi hòa, báo riêng phần mất, không chọn một trong hai. Không dùng thông tin tên, ID ảnh nguồn hoặc ảnh khác trong tính điểm. Không đánh giá chất lượng ảnh qua nhiều đối tượng bằng nhãn đơn. N=0 chỉ cho thấy ảnh sai thiên về tên của truy vấn, không cho biết chắc ảnh đó chứa gì.

## Quy tắc chọn hướng

So trực tiếp khối lượng mất S=0,P=N=1 với S=P=N=1 và phần có ít nhất một photo không phân biệt đúng. Nếu chủ yếu là S=0, ưu tiên tìm thông tin mà CLIP chưa khai thác ở sketch. Nếu chủ yếu cả ba đúng, kiểm tra cách so khớp làm mất thứ tự mặc dù hai tên đúng. Nếu photo thường sai, ưu tiên đánh giá tính mơ hồ của từng photo. Các nhóm chỉ là phân bổ lỗi, không là cận mAP có thể thu lại. Tách thêm theo độ sâu cùng một split, báo tỷ lệ trên toàn bộ mức mất cùng số điểm, tránh bỏ qua ca trắng. Không đặt ngưỡng cho nhóm sau khi thấy số. Đối chiếu các nhóm chính với phân bổ khi dùng thang xác suất gốc cho cả hai bảng qua từ.

Kiểm tra trực tiếp bằng liệt kê cặp ở một số truy vấn, tổng phải bằng 100−AP trên từng sketch kể cả không có ảnh đúng trong 200. Giữ toàn bộ bản trùng. KD-SBIR, P@K, trắng, hạng đầu, bootstrap 10.000 lần ghép lớp seed 42. Chỉ chạy trên hai split Sketchy. Không dùng TU-Berlin.
