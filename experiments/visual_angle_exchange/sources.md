# P120 · Kiểm tra tiền lệ và đối chứng, 25/12/2026

Từ khóa gồm CLIP attribution matched perturbations angular norm, activation patching perturbation matched direction, residual CLIP attention MLP indirect effects. Kênh tìm kiếm chưa trả danh sách khả dụng. Xác minh trực tiếp tài liệu gốc bằng trang arXiv. Đây là phép thử, chưa nhận tính mới phương pháp.

[Gandelsman, Efros và Steinhardt, v3, §3.2–3.3](https://arxiv.org/html/2406.04341v3). Họ phân biệt hiệu ứng trực tiếp, bậc hai và gián tiếp và đo ảnh hưởng bù trừ sau can thiệp trên các neuron CLIP. Độ giảm hiệu năng phụ thuộc ta cho phép thành phần nào tính lại. Từ đó giữ nguyên giá trị góc đầu ra trong đối chứng để kiểm tra việc thay đường truyền có chỉ đổi biên độ hay không. Độ dịch ẩn chưa được khớp. Không dùng từ vựng, tác động trung bình trên dữ liệu hay phân rã học được.

[P114](../P114/sources.md) đã ghi tiền lệ của x+m(x+a), P114 so với hướng tùy ý. P119 can thiệp ở MLP và chưa khống chế góc của Psham. P120 đối chiếu hai hướng thực lấy từ cùng một ảnh và hai góc khác nhau. Dùng lại FP, P01 và đối chứng bỏ đường cộng. Phép chiếu lên tiếp diện và đổi góc là hình học cơ bản. Cách đếm ghép cơ hội trên cùng thứ tự KD dùng nhãn sau chấm, không phải thành phần suy luận. Phép tráo vị trí chỉ là đối chứng, hoán vị ngược có liên hệ với hoán vị gốc.
