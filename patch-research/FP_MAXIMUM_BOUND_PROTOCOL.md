# Có đáng chỉnh trọng số của patch mạnh nhất?

[Phần vượt FP](FP_MIRROR_MAX_RESULTS.md) phân biệt được khoảng 60% cặp sát hạng. Xét mọi điểm s + λ(M−s) với s là FP hai hướng, M là trung bình hai cực đại có cả FP, 0 ≤ λ ≤ 1.

Chia [0,1] thành 64 khoảng để **chặn trên**, không chọn λ. Trên mỗi khoảng, đẩy mọi ảnh đúng lên đầu mút cao, ảnh sai xuống đầu mút thấp. Dùng [cận prefix](patchstudy/proposal_bounds.py) cho AP@200. So cận hệ số chung và cận cho phép mỗi sketch một hệ số với FP gốc cộng 5. Dừng nếu cận chung không đủ trên một split.

Chỉ hậu kiểm. Lặp KD-SBIR ở hai đầu, kiểm λ=0,5 nằm trong cận. [Giao thức](GOAL.md), seed 42.
