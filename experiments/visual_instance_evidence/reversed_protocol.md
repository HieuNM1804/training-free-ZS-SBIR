# Đổi sketch cung cấp query text

Phân tích bổ sung được xác định sau khi quan sát rằng một sketch khác cùng lớp có tỷ lệ thắng cao hơn sketch gốc trên các bộ ba cân bằng theo text của sketch gốc. Gọi hai sketch là A, B. Giữ nguyên class, toàn bộ ảnh được phép, hai cosine thị giác và cặp A/B. Ghép lại các bộ ba theo điểm text của B, sau đó theo điểm text của một sketch khác lớp được chọn bằng hash. Đối chứng cuối kiểm tra liệu B có lợi thế chung trên các bộ ba độc lập với cả hai sketch hay không.

Hiệu ứng đối xứng là trung bình của phần lợi khi dùng cosine B trong lúc giữ text A và phần lợi khi dùng cosine A trong lúc giữ text B. Mỗi hiệu số dùng cùng các bộ ba. Trước khi đọc kết quả, yêu cầu dựng lại chính xác số liệu khi giữ text A từ lần chạy đầu. Do B khác A nhưng cùng lớp, phép thay B chỉ dùng để chẩn đoán sự phụ thuộc giữa hai cách đọc của một sketch. Giá trị của nó không diễn giải được thành mức tăng mAP cho inference một sketch.

Do hai sketch đúng lớp và sai lớp ghép gần nhất vẫn có thể có khoảng cách text rất khác nhau, tính thêm kết quả trên phần mẫu có độ chênh cosine text tối đa 0,01. Ghi số lượng còn lại và khoảng tin cậy bootstrap theo lớp, đồng thời giữ kết quả trên toàn bộ mẫu.
