# FP có cần từ để so khớp gián tiếp?

[Phân rã P376](DIRECT_GAP_RESULTS.md) cho lợi thế lớn khi so phân bố. [Geva](https://aclanthology.org/2021.emnlp-main.446/) xem MLP như bộ nhớ. [Phân rã CLIP](https://proceedings.iclr.cc/paper_files/paper/2024/file/5085a2b8c298edeadc46b9ffe6df5f64-Paper-Conference.pdf) cho phép đọc hướng ghi. [Thí nghiệm cũ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/eeb84702/experiments/neuron_correspondence/experiment.json) dùng neuron block 11 và text.

Chiếu 3.072 cột MLP cuối bằng phần tuyến tính của đầu ra FP, chuẩn hóa từng hướng. Mỗi ảnh tính softmax cosine với các hướng ở nhiệt độ nghịch của checkpoint. Chấm dot hai phân bố.

So FP, P376, hướng quay chung, đổi dấu, cosine logit đã trừ tâm và từ CLIP cùng nhiệt độ. Dừng nếu không +5 so FP hoặc không hơn hướng quay. [Điều kiện](GOAL.md).
