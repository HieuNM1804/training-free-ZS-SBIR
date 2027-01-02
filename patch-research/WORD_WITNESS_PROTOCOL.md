# Mỗi từ có được sketch ủng hộ trước khi gặp photo?

[Chọn theo photo](PATCH_NAMING_RESULTS.md) thường đổi tên. Dùng [MCM](https://proceedings.neurips.cc/paper_files/paper/2022/hash/e43a33994a28f746dcfd53eb51ed3c2d-Abstract-Conference.html) và [GL-MCM](https://arxiv.org/abs/2304.04521) làm đối chiếu. Giữ 32.875 từ và β=90 của P376. Từng patch sketch FP cạnh tranh trên từ điển. Với mỗi từ, lấy xác suất cao nhất từ Q và 49 patch. Đây là vector nhỏ nhất chặn trên cả 50 phân bố theo từng tọa độ. Dot với B của photo. Không dùng ảnh khác.

So FP, P376, thay patch bằng FP, bỏ Q, lấy max trước softmax và trung bình. Đếm lượt trắng cứu/mất. Dừng nếu dưới +5 so P376. [Điều kiện](GOAL.md).
