# P112 · Patch nhận một bản sao của CLS hay mất tương tác cục bộ?

Khóa trước điểm P111 và P112. Phát triển Ext-1, offline, hai T4, RGB, một sketch mỗi lần, đủ 17.100 photo, OpenAI CLIP ViT-B/32 đóng băng, không đổi cosine hay KD. P110 bỏ hướng CLS giúp sketch nhưng hại photo. Phép chiếu không chỉ ra đường truyền. Lịch sử e04f01ef ghi nhận điểm đọc sau attention 11 giảm gần 5 rồi hồi ở MLP 11. Phân biệt tín hiệu đi từ CLS vào patch ở block 11 với chiếu trên vector cuối. Không khẳng định đã biết nguyên nhân. Nếu hiệu ứng nhỏ thì dừng hướng.

[Ma và cộng sự, v1, phương trình 5](https://arxiv.org/html/2611.40443v1) chặn đường patch đọc CLS. Mức 0 tại đúng block 11 là đối chứng, không phải toàn bộ can thiệp nhiều tầng của họ. Với mỗi head, g_i là attention patch i tới CLS, v là value CLS, t_i là tổng value patch có điều kiện không đọc CLS. Đặt b = tổng g_i t_i / tổng g_i. Công thức trước out_proj là

    o_i = t_i + g_i(b − t_i) + g_i(v − b)
    m_i = t_i + g_i(b − t_i)

m là thay v bằng hằng duy nhất giữ nguyên tổng t. Dạng tương đương [I − diag(g) + ggᵀ/(1ᵀg)]t, một phép làm trơn bảo toàn tổng ở từng head. Đã có tiền lệ ma trận hai chiều tổng 1. Phần cần kiểm chứng là tách chính xác hai tác động của một cạnh rồi dùng cổng có sẵn bảo toàn tổng trong sketch. Không nhận phép làm trơn là mới. Dùng FP nội bộ như P108, thay duy nhất thông điệp block 11 ở sketch, sau đó đi qua MLP và đọc 49 patch. Không thêm Qproj, không tham số. Chi phí tuyến tính theo số patch sau attention. Không lưu liên truy vấn.

## Dự đoán và điều kiện bác bỏ

Gọi S=g(b−t) và I=g(v−b), thí nghiệm nhân tố trên sketch giữ t, bật riêng S (QM), riêng I (QI), cả hai (FP), không thành phần nào (QT). Dự đoán QM thắng FP và QT cả AP lẫn tỷ lệ cặp đúng, CI95 ghép đều dương. Nếu QM không hơn QT, giả thuyết cần giữ tương tác giữa các patch bị bác. Nếu QM không hơn phương án tráo g giữa vị trí rồi tính lại b (Sham, seed 42), hoặc thua g đồng nhất (Equal), chưa có bằng chứng cần cấu trúc theo vị trí. Đối chứng quay giả Angle cùng độ dời vector cuối với QM. Dự đoán lợi ích bỏ I lớn hơn ở sketch so với photo. Tách từng phía, thử hai phía và dùng đối chứng bỏ trực tiếp cả cạnh. Trên các cặp FP sai gần biên mà Qproj sửa được, dự đoán QM chuẩn hơn Sham, kiểm tra nhóm FP và Qproj cùng sai theo lớp, độ sâu và biên. Đo hỏng mới cả ở nhóm vốn đúng. Phân tích này có điều kiện, không suy ra nhân quả từ riêng nhóm đó.

Giữ khi QM hơn Qproj, FP và mọi mốc thị giác mạnh hợp lệ ít nhất 2 điểm mAP@all, thắng QT, Sham, Equal và Angle với cận dưới CI95 >0, mọi lần bỏ một lớp vẫn hơn đối chứng mạnh, cặp sửa nhiều hơn hỏng và ảnh đúng vào top 200 nhiều hơn ra. Báo cả chênh với CLIP gốc. Bootstrap lớp 10.000 seed 42. Không thay đổi hệ số. Kế thừa đầu đọc FP từ P108 cùng phần đọc thông điệp Gandelsman và loại self của Chew. Đối chứng cạnh của Ma. Hướng can thiệp có thể trùng phép làm trơn trên đồ thị sao nên chưa xác lập tính mới.
