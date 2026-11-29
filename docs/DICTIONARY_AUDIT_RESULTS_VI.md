# Giới hạn diễn giải semantic của bản thích nghi SITH

Đây là chẩn đoán sau pilot SITH giảm điểm, không phải method retrieval. Mọi tính toán chạy trên Kaggle offline hai T4, inference_mode, CLIP ViT-B/32 đóng băng. Không gradient/training, không thêm dữ liệu hoặc checkpoint. Mỗi điều kiện có 256 vector, cùng solver năm atom và cùng dictionary chuẩn hóa.

| Target | Năng lượng giải thích, Ext-1 | Năng lượng giải thích, Ext-2 |
|---|---:|---:|
| Chính atom của từ điển | 100,000% | 100,000% |
| Embedding ảnh gallery | 15,098% | 15,122% |
| Hướng singular đã decode | 4,845% | 4,858% |
| Đảo dấu hướng singular rồi decode | 5,086% | 5,029% |
| Hướng ngẫu nhiên qua cùng decoder | 4,494% | 4,418% |

Đối chứng dương được tái tạo chính xác: residual lớn nhất bằng 0. KKT của các bài toán nhỏ đều dưới 9e-16. Đây là xác nhận solver trên support đã chọn, không phải bảo đảm support thưa tối ưu toàn cục.

Hướng SITH nhỉnh hơn random khoảng 0,351/0,440 điểm phần trăm năng lượng, nên không gọi hai điều kiện tương đương. Tuy nhiên, với cách decode, dictionary và độ thưa đang dùng, hơn 95% năng lượng target vẫn chưa được giải thích. Không có kiểm định cho rằng chênh lệch nhỏ này đủ xác định circuit semantic. Hai gallery có lớp trùng và cùng model, không phải hai lần xác nhận độc lập.

Năng lượng được tính là 1 trừ bình phương residual của target chuẩn hóa. Đây là độ khớp hình học trong phép tái tạo cụ thể, không phải phần trăm thông tin semantic được giải thích, cũng không phải trần của mọi cách đọc CLIP. Decoder và mean reference có thể đóng góp vào residual; assay chưa tách hết các nguyên nhân đó.

Kết hợp với pilot SITH query-task giảm mAP và không vượt hoán đổi hệ số, kết quả không hỗ trợ tiếp tục sửa mạng bằng các hệ số này. Không mở rộng dò độ thưa hoặc dictionary sau kết quả âm. Không chấm TU. Không bác bỏ SITH gốc vốn dùng tài nguyên và cấu hình khác.

Đã kiểm tra mười điều kiện với tensor residual/energy, đối chứng dương, checksum nguồn và tensor. [Protocol](DICTIONARY_AUDIT_PROTOCOL.md) · [Kiểm chứng](results/sith-dictionary-identification/remote-snapshot/verification.json) · [Pilot retrieval](SITH_QUERY_RESULTS_VI.md). Archive SHA-256: `5ea5d83ce4b11e635d783afdb9b0282a76eb0518b311682302a4f9fee6b27eac`.

Mục tiêu method mới tăng 4–5 mAP vẫn chưa đạt; đây chỉ là bằng chứng để loại một cơ chế đã thử.
