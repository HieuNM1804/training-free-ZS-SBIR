# Kiểm tra khả năng đổi trạng thái tổng hợp giữa hai hình

Mỗi cặp sketch và ảnh giữ riêng các patch đã đọc qua 11 block của CLIP. Tại block cuối, thay CLS của sketch bằng CLS của ảnh và thực hiện phép thay theo chiều ngược lại. Chấm bằng tổng độ đổi phân bố 601 tên công khai sau hai can thiệp. Chỉ đọc CLS đầu ra của block cuối giúp giảm chi phí mà vẫn tái hiện kết quả block đầy đủ.

Phép thử dùng tất cả 14.179 / 12.694 sketch, tương ứng gallery 17.100 / 12.552 ảnh. Nhãn chỉ xác định các cặp khó sau khi tính thứ hạng Semantic. Mỗi truy vấn lấy ảnh đúng mạnh nhất và ảnh sai mạnh nhất. Đây là chẩn đoán hồi cứu, không phải mAP truy hồi.

| Phép đo | Ext-1 chọn đúng trên cặp khó (%) | Ext-2 chọn đúng trên cặp khó (%) |
|---|---:|---:|
| Cosine thị giác | 40.83 | 44.95 |
| Đổi CLS và chạy block cuối | 45.78 | 46.31 |
| Cộng hiệu CLS vào đầu ra gốc | 45.91 | 44.22 |
| Đổi riêng CLS đưa vào sketch bằng ảnh ngẫu nhiên | 44.13 | 46.59 |

Đối chứng residual_only giữ nguyên đầu ra attention và MLP đã có, rồi cộng hiệu hai CLS trước LayerNorm và projection cuối. Nó kiểm tra liệu thay đổi chỉ đến từ đường cộng residual. Đối chứng ảnh ngẫu nhiên chỉ tráo donor đi vào sketch. Chiều can thiệp vào ảnh vẫn giữ donor sketch thật.

Khi thay CLS bằng chính nó, cosine giữa phép chạy rút gọn và block gốc vượt 0,999999. Seed 42 kiểm soát donor ngẫu nhiên. Tất cả trọng số giữ cố định và chạy trong inference_mode.

Can thiệp không vượt đối chứng cộng tính trên cả hai split. Trên toàn bộ các cặp, accuracy của can thiệp là 57,66% / 59,29%, còn Semantic là 69,20% / 64,15%. Các cặp được chọn từ Semantic nên cần đọc tỷ lệ thắng có điều kiện cùng kết quả toàn bộ. Bằng chứng hiện tại chưa đủ để triển khai ranking đầy đủ hoặc ghép vào baseline.

Phép phân tích thêm sau pilot lấy hiệu điểm can thiệp và đối chứng cộng tính đạt 54,50% / 55,54% trên cặp khó, nhưng chỉ 43,91% / 48,20% trên toàn bộ cặp. Điều đó chưa hỗ trợ một quy tắc chấm độc lập.

Nguyên lý interchange intervention tham khảo Causal Abstractions of Neural Networks, NeurIPS 2021. Dùng can thiệp trên CLIP không tự tạo methodological novelty. Muốn phát triển cần bằng chứng về một biến ngữ nghĩa có tác động xuyên miền, vượt đối chứng cùng đường residual. Pilot hiện tại dừng ở chẩn đoán. [Paper nguồn](https://proceedings.neurips.cc/paper_files/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html)

[Mã pilot](pilot.py) · [Mã can thiệp](../../../tf_sbir/state_interchange.py) · [Kết quả đầy đủ](full-results.zip)
