# Giải mã theo vị trí ẩn trước khi lấy kỳ vọng

19/12/2026 · `research/latent-address-decoding` trên `4922e206` · ViT‑B/32, T4, Ext‑1 phát triển. [Kế hoạch và nguồn](role_latentcls-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_latentcls.py) · [Kiểm tra giải tích](../../../experiments/ext1_pair_replay/check_role_latentcls.py) · [CPU](../../../experiments/ext1_pair_replay/role_latentcls_report.py) · [Bảng](role_latentcls.txt) · [NPZ](role_latentcls.npz).

**Loại MVP.** Dù kết quả dương ở 20/25 lớp và cùng chiều ở cả hai độ sâu, mức thay đổi nhỏ hơn nhiều so với ngưỡng +1,5 điểm. Không đưa vào cấu hình z đã chốt. Không chạy trên các bộ khác.

| Giải mã | mAP | P@100 | mAP@200 | Thắng nguồn (%) |
|---|---:|---:|---:|---:|
| CLS gốc, z |78,014|80,176|81,106|54,926|
| Giữ dãy xác suất mới, gán theo thứ tự từ cũ trong từng nhóm |78,058|80,231|81,143|54,988|
| Kỳ vọng sau giải mã |78,165|80,337|81,257|55,004|

Dùng attention gốc của CLS, mọi vị trí kể cả cạnh tự chú ý. Với mỗi ảnh, trạng thái điều kiện là kỳ vọng của CLS trước MLP cuối nếu quan sát địa chỉ được đọc bởi một head chọn đều mà không biết chỉ số head. Lấy kỳ vọng sau MLP và phép giải mã từ cho một vector z mới có cùng số chiều. Không thay trọng số, prior, prompt, kích thước ảnh hay điểm sau truy hồi. Từng ảnh chạy backbone một lần. Chi phí phát sinh ở 50 phép giải mã cuối mỗi ảnh, thay cho một lần ở z. Giữ mọi ảnh trùng.

Chênh mAP +0,151 [0,088, 0,220] so với z, +0,107 [0,062, 0,160] so với đối chứng giữ thứ tự cũ. Hiệu thứ hai dương ở 22 lớp. Đối chứng giữ cùng tổng khối lượng và dãy xác suất trong từng nhóm, nên có bằng chứng cho thay đổi ở việc từ nào nhận xác suất nào. Chênh thắng ảnh nguồn so đối chứng này +0,016 [−0,006, 0,042] điểm phần trăm. Bootstrap ghép theo 25 lớp, 5.000 lần seed 42, điều kiện trên gallery cố định. Chỉ dùng nhãn sau mã hóa.

Khoảng cách biến phân toàn phần trung bình giữa posterior cũ và mới là 0,0143 trên sketch và 0,0157 trên photo. Từ có xác suất lớn nhất chỉ thay ở 1,62% sketch và 0,92% photo. Phân kỳ Jensen–Shannon có trọng số giữa các phân bố điều kiện là 0,0302 và 0,0294 nat. Như vậy can thiệp vào vị trí một head trong 12 head tạo thay đổi nhỏ. Không thể dùng hiệu này để nói rằng mọi cách gộp attention đều tốt như nhau hoặc đã phục hồi tín hiệu hình dạng.

Bảng CLS và từ kiểm tra lại khớp SHA‑256 với dữ liệu cũ. Mỗi vector ảnh native khớp cache từng phần tử. Sai số tối đa giữa kỳ vọng trạng thái điều kiện và CLS trước MLP là $1,44\cdot10^{-6}$ hoặc nhỏ hơn. Đã liệt kê toàn bộ trường hợp với ba head, bốn vị trí trên tensor giả và xác nhận bất biến khi đổi gốc riêng từng head với cùng trung bình.
