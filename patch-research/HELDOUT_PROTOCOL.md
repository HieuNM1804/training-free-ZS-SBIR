# Photo chọn rồi tự chấm có gây nhầm?

[Đối chứng lớp](TRANSFER_CONTROL_RESULTS.md) cho thấy photo sai có thể hướng sketch sang patch kém. Mượn nguyên tắc [tách chọn và chấm](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) và ý tưởng [xét riêng head CLIP](https://openaccess.thecvf.com/content/ICCV2025/papers/Duan_DIH-CLIP_Unleashing_the_Diversity_of_Multi-Head_Self-Attention_for_Training-Free_Open-Vocabulary_ICCV_2025_paper.pdf).

Phân rã FP photo thành tổng 12 đóng góp qua phép chiếu tuyến tính, cùng mẫu số. Với từng head h, 11 head khác chọn cosine lớn nhất giữa FP và 49 patch sketch. Cộng điểm của h tại lựa chọn ấy. Head không độc lập.

So FP, cực đại tự chấm và chính 11 head chấm. Đo riêng thắng/thua trên các cặp đã ghép. [Chấm toàn gallery](GOAL.md). Dừng nếu không đạt +5 hoặc không hơn đối chứng.
