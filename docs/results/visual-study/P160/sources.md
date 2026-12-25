# Nguồn và giới hạn của P160

* Đối chứng trong dự án b1a4d491 tách query thành bias, offset LayerNorm và phần phụ thuộc vào hướng CLS đầu. Thí nghiệm cũ đưa cả key CLS vào mẫu số. P160 kiểm tra sai khác thứ tự của cặp patch trong đầu đọc 49 patch và không chấm một cấu hình affine mới. Thứ tự cặp patch bất biến khi bỏ key CLS khỏi mẫu số. Độ lớn đầu ra từng head có thể đổi.
* [Query-Key Normalization for Transformers, Henry và cộng sự, 2020](https://aclanthology.org/2020.findings-emnlp.379/) chuẩn hóa riêng Q, K trong attention và học hệ số. P160 đo mức dịch đầu vào để hai logit bằng nhau. Không chuẩn hóa lại từng key, không đưa hệ số vào mô hình. Đối chứng dùng độ dài hiệu key có cùng điểm yếu về đổi cơ sở như mọi chuẩn Euclid trên key.
* [P109](../P109/README.md) cung cấp AP đứng ngoài encoder. [P155](../P155/README.md) cho thấy cần phân biệt tín hiệu về AP với tín hiệu về thay đổi AP. Chưa có bằng chứng cho một phương pháp mới.
