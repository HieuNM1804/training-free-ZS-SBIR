# Phần ghi chung có làm giảm chất lượng FP?

[Bỏ phần chung](PATCH_WRITE_RESULTS.md) khi chọn và đọc cùng patch bằng nhãn tăng 0,21 / 2,25 điểm, nhóm cả hai dưới 50 tăng 3,00 / 6,12. [Wang, ICLR 2022](https://arxiv.org/abs/2203.05962) tách thành phần không đổi theo vị trí. Ở đây chỉ trừ trung bình 49 đầu ra MLP 11 trên sketch, giữ residual, đọc lại FP, photo nguyên bản.

Đối chứng giữ attention hoặc value gốc, bỏ cả MLP, chỉ giữ phần chung, bỏ trung bình của toàn trạng thái sau MLP. So FP và P376. [Toàn gallery](GOAL.md). Dừng nếu CI95 không dương cả hai split hoặc ngay cả khi biết chọn giữa FP và bản bỏ phần chung cũng thiếu +5.
