# Một góc nhìn có đủ chọn đúng patch?

[Chấm chéo](FP_CROSS_CHECK_RESULTS.md) phân biệt được hai patch. Khi chọn trong 49 patch, tín hiệu đó còn đủ mạnh?

Dùng cosine lớn nhất như [FILIP, ICLR 2022](https://arxiv.org/abs/2111.07783). FP của bản tô xám chọn một patch trên sketch gốc. So patch đó với FP từng photo. Đối chứng bằng bản gốc, lật và FP hai bản. Dừng nếu thua FP gốc trên một split.

Chỉ khi đánh giá, đo AP trên phần ảnh `ext_` khi thay tín hiệu chọn bằng ảnh nguồn, từng ảnh trong 99 ảnh cùng lớp khác hoặc ảnh sai lớp. Tách nhóm cả bốn mốc có AP dưới 50. Chỉ báo điểm chính trên toàn gallery.
