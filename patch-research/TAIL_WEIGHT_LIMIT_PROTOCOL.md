# Đổi tổng trọng số sau hạng 32 có đủ?

[P1053](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1053/README.md) và [cận trước](FP_MAXIMUM_BOUND_PROTOCOL.md) gợi ý kiểm tra họ điểm aH+bT, a,b ≥0, a+b>0. H và T lần lượt là phần của P376 do 32 từ đầu và tất cả từ sau của sketch. Bao cả hai đầu mút.

Chia miền thành H+λT và T+λH, λ∈[0,1]. Dùng 64 khoảng mỗi chiều, mốc 0 và 2^(−i/4) với i=0..63. Trong từng khoảng, cho mọi ảnh đúng điểm cao nhất và mọi ảnh sai điểm thấp nhất. Với AP@200 dùng [cận prefix](patchstudy/proposal_bounds.py). Tính cận cho hệ số chung và riêng từng sketch. Dừng họ nào không thể +5 trên mỗi split. Nhãn chỉ dùng đánh giá.
