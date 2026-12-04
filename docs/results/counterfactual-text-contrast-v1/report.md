# Mô tả phản chứng bằng phép phản xạ embedding sketch

Một ảnh RGB chọn danh từ ngoài tám từ của sketch làm lời giải thích cạnh tranh. Phản xạ embedding sketch để đổi chỗ hai cosine của cách diễn giải gốc và danh từ cạnh tranh, giữ nguyên các thành phần trực giao với hướng thay đổi. Giải mã lại thành text bằng đúng baseline. Điểm cuối là cosine giữa RGB gốc và hướng từ mô tả phản chứng về mô tả gốc. [Phương pháp, prior art và đối chứng](../../../experiments/counterfactual_text_contrast/protocol.md)

| Benchmark | mAP (%) | Δ mAP (điểm) | Precision (%) |
| --- | ---: | ---: | ---: |
| Sketchy-Ext-1 | 65.958 | -0.694 | 71.631 |
| Sketchy-Ext-2 | 67.356 | -1.087 | 64.696 |
| TU-Berlin-Ext | 66.576 | -1.490 | 71.436 |

Mốc so là baseline β = 30, k = 8 trên 601 từ. Dùng mAP@all và P@100 cho Ext-1, TU-Berlin, mAP@200 và P@200 cho Ext-2. Các split đã được khảo sát. Đã khóa phương pháp trước lượt chấm, tái lập từng AP/P baseline và kiểm tra mọi thứ hạng bằng evaluator KD-SBIR gốc. [Kiểm chứng độc lập](validation.json)

Phép trừ trực tiếp một danh từ tĩnh đạt mAP **66.239 / 67.814 / 67.159%**. Sau khi ghép chính xác góc của đối chứng tĩnh với query ban đầu, kết quả là **66.161 / 67.702 / 66.996%**. Cả hai đều cao hơn phép phản xạ. Khi ghép một ảnh đúng với hai ảnh sai ở hai phía rất gần về điểm baseline và giữ cùng danh từ đối chứng, mức chênh tỷ lệ thắng giữa phản xạ và phép trừ tĩnh chỉ là **0.017 / -0.011 / -0.255 điểm phần trăm**. Phần thông tin riêng được giữ khi phản xạ chưa chứng minh được lợi ích cho retrieval.

Tỷ lệ danh từ đầu tiên của RGB nằm trong tám từ sketch là **61.387 / 57.258 / 67.821%** cho các cặp đúng lớp và **1.158 / 1.817 / 1.939%** cho các cặp sai lớp. Các tỷ lệ này chỉ phục vụ chẩn đoán. Danh sách ví dụ cho biết hai mô tả và điểm thật ở các sketch gần trung vị của nhóm tăng và nhóm giảm AP. [Ví dụ từng sketch](cases.json) · [Ext-1](sketchy_1.json) · [Ext-2](sketchy_2.json) · [TU-Berlin](tuberlin.json)

Các công trình về khoảng cách tới biên đã phân tích hình học giữa hai prototype. Trong SBIR, Koley et al. học bộ chuyển sketch thành token và kiểm tra tác dụng của tính tổ hợp trong Bảng 3. Khả năng biến sketch thành text đã có tiền lệ. Thí nghiệm ở đây chỉ đánh giá giá trị riêng của việc dựng mô tả đối chứng từ một sự thay đổi xác định trong sketch đóng băng. [Koley et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Koley_Youll_Never_Walk_Alone_A_Sketch_and_Text_Duet_for_Fine-Grained_Image_Retrieval_CVPR_2024_paper.pdf)
