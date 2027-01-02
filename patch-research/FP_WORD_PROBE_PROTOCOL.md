# Từ dự đoán có chọn được patch không?

[Ảnh khác đúng lớp](FP_PROBE_RESULTS.md) gần tương đương ảnh nguồn. Thử thay ảnh ấy bằng từ do CLIP suy ra từ chính sketch.

Theo [FILIP](https://arxiv.org/abs/2111.07783), mỗi từ chọn patch có cosine cao nhất. Lấy kỳ vọng điểm patch–photo theo phân bố 32.875 từ của P376 bốn bản. Không cắt top k. Đối chứng bằng từ đầu, trọng số đều, từ chấm thẳng photo, FP và P376.

Chỉ evaluator đo AP nếu biết chính xác tên lớp. Dừng nếu thua FP hoặc P376 bốn bản trên một split. Chưa nhận là đóng góp mới.
