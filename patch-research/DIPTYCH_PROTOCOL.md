# CLIP có nhận ra hai hình cùng loại khi nhìn chung?

Dùng [gợi ý thị giác](https://openaccess.thecvf.com/content/ICCV2023/papers/Shtedritski_What_does_CLIP_know_about_a_red_circle_Visual_prompt_ICCV_2023_paper.pdf). Đặt sketch và photo cạnh nhau, đổi bên rồi lấy trung bình. Đo chênh cosine hai câu cùng loại và khác loại. Trừ đáp ứng riêng từng hình, cộng lại nền trắng.

Chẩn đoán trên P376 bốn bản. Ghép một lỗi với một quyết định đúng, cùng sketch, lớp đối thủ, khoảng hạng phía trên và khoảng tỷ số điểm (1,25–2 hoặc trên 2). Seed 42, nhãn chỉ ở evaluator.

Chỉ chuyển sang truy hồi nếu vượt 50% ở cả hai split và hơn giữ nguyên hai đáp ứng riêng. Báo riêng truy vấn trắng.
