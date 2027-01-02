# Đối thủ giảm do hướng hay do góc?

[Thay đổi biên](PATCH_GAINS_RESULTS.md) có thể do chọn đối thủ trên trục FP. Với mỗi patch thắng ở A, tách chính xác phần song song FP và phần vuông góc. So với kỳ vọng nếu xoay đều quanh FP giữ nguyên góc. Đối chiếu mọi patch còn lại sau khi khớp góc với patch thắng, và chính patch thắng đảo hướng phần vuông góc.

Đo biên ở B đối với lớp sai mạnh nhất theo FP ở A và các lớp sai khác. Tách vị trí đầu, thứ hai, và trung bình còn lại. So với đối chứng chọn patch gần FP. Chỉ ưu tiên nhận diện đối thủ nếu hướng thật tăng biên trước lớp mạnh nhất hơn lớp thứ hai trên cả hai split. [Hậu kiểm](SHAPE_TRACE_PROTOCOL.md).
