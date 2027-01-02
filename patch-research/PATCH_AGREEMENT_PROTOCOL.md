# Hướng ghi có xác nhận nội dung sẵn có?

[Thử tách MLP](PATCH_WRITE_RESULTS.md) và [đường truyền qua attention, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff73af253974e6144c4eddf896d3095a-Abstract-Conference.html) gợi ý một dự đoán. Patch tốt có vector FP trước MLP 11 cùng hướng với phần MLP ghi riêng cho nó.

Chọn một ô tối đa cosine giữa vector trước MLP và phần ghi trừ trung bình 49 ô, chiếu tuyến tính qua LN, V và đầu ra FP, bỏ hằng số của phần ghi. Dùng patch gốc sau MLP so từng photo FP. Đối chứng bỏ trừ trung bình, tráo phần ghi, dùng độ lớn, chọn gần FP.

[Hai gallery đầy đủ](GOAL.md). So với FP và P376. Báo tỷ lệ trúng ba ô AP cao nhất. Dừng nếu kém chọn gần FP hoặc ngay cả chọn đúng giữa FP và phương pháp cũng không đạt +5.
