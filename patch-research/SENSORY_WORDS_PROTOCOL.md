# Các tên liên quan cả nhìn và chạm có giúp đối sánh nét vẽ với photo?

## Quyết định chọn hướng

- [Hai bản FP](FILL_BALANCE_RESULTS.md) có trần 73,303 trên Ext-1 khi chọn một bảng cho mỗi truy vấn. [Xóa nét](INK_GEOMETRY_RESULTS.md) thua cách đọc hai bản đơn giản và đắt hơn. Chưa đầu tư thêm vào hai cơ chế đó.
- [Ba quyết định đúng](ERROR_TRIAD_RESULTS.md) nhưng vẫn xếp ngược đóng góp 13,26 / 6,90 điểm thiếu. [Hỏi lại hai tên do ảnh tự chọn](PAIRED_NAMES_RESULTS.md) không khôi phục được và còn mất 2,24 điểm Ext-2. Hướng còn mở là tiêu chí để một từ được dùng làm cầu nối giữa ảnh RGB và nét phác.
- [THINGS](CORE_COMPETITION_RESULTS.md) loại nhiều tên hữu ích khi cắt cứng. [P1114](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P1114/README.md) cho thấy bù cố định từng từ trên sketch gây xung đột. Thử một tiêu chí ngữ nghĩa độc lập trên phía photo, giữ từ thiếu thông tin ở mức trung tính. Nếu yếu, rời nhóm ưu tiên từ tĩnh. Chưa xem +5 so FP là bằng chứng riêng cho tiêu chí này.

## Cơ sở và giới hạn

[Yang và Fan](https://arxiv.org/abs/2106.02775) nghiên cứu sự khác biệt giữa vẽ vật cụ thể và vẽ loại vật. [Nghiên cứu đối chiếu bằng thị giác và xúc giác](https://pubmed.ncbi.nlm.nih.gov/15129753/) cho thấy con người có thể nhận ra hình dạng 3D qua hai giác quan. Giả thuyết cần bác bỏ là các tên có liên hệ cả hai giác quan ưu tiên vật thể có hình dạng, tránh một số liên tưởng màu sắc, bối cảnh và phong cách mà CLIP nhận từ photo. Xúc giác cũng phản ánh chất liệu, còn con người ít chạm nhiều loại vật. Không có nhãn hình dạng để kết luận về đặc tính đó.

Dùng bảng trung bình từ [Lynott và cộng sự](https://doi.org/10.3758/s13428-019-01316-z), [OSF rwhs6](https://osf.io/rwhs6/), tệp 48wsc, CC BY 4.0. Đây là thông tin bên ngoài do người đánh giá, không chứa ảnh đích hay mô hình. [Kennington](https://aclanthology.org/2021.conll-1.11/) đã kết hợp Lancaster và đặc trưng thị giác để huấn luyện mô hình ngôn ngữ. [Sain và cộng sự](https://arxiv.org/abs/2303.13440) đã dùng CLIP và prompt cho ZS-SBIR. Không nhận bảng, việc nhân trọng số hay dùng CLIP là mới.

## Một phép thử có đối chứng

Giữ nguyên sketch Q, photo B, từ điển P376, hệ số 90. Ánh xạ chính xác chuỗi CLIP đã bỏ khoảng trắng hai đầu và đổi chữ hoa vào 39.707 dòng. Không đổi số nhiều, không thêm từ. Gọi V, H, A là mức nhìn, chạm và nghe trung bình. Trên các từ có số liệu, đặt w = V H / trung bình(V H) của các từ đã khớp. Tích biểu diễn điều kiện cả hai cùng mạnh, không giải thích là xác suất đồng thời. Từ thiếu số liệu nhận w = 1. Với phân bố từ q và p, chỉ mục photo là p w / (p·w). Điểm là tích vô hướng với q.

So với V, H, V², V A và nhân V với H tráo. Mỗi phép chia cùng kiểu cho trung bình riêng. Tráo H trong từng nhóm cùng phần nguyên V, cùng nhóm 4.096 ID BPE, seed 42, giữ V và các vị trí khuyết. Thêm đối chứng chuyển đúng đa tập trọng số V H sang thứ tự V để giữ độ phân tán, ưu tiên ID thấp khi bằng. Tách tử/mẫu, đối chứng cắt cứng THINGS, FP, P376, P376 hai bản. Báo phần khối lượng đã khớp thực sự ở mỗi phía. Tái dùng ba quyết định gốc để đo lỗi 111 sau thay thứ hạng. So với P376 ở hai split, cần giảm phần mất 111, tăng mAP với cùng dấu và vượt đối chứng chỉ dùng V, tráo H và hai bản. Nếu không thì dừng, không quét hệ số. Dù vượt vẫn cần kiểm tra độ bất định và tính mới.

Hai gallery đầy đủ, mAP, P@K, trắng top 200, hạng đúng đầu, bootstrap ghép lớp 10.000 lần seed 42. Dùng KD-SBIR cho các hàng, dựng lại đề xuất từ pixel khi thay các ảnh khác. Không thử TU-Berlin. Nhãn chỉ dùng sau tính điểm.
