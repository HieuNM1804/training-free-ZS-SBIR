# Sketch xác định một tập khả năng có đủ để tìm photo?

22/12/2026 · `research/sketch-set-containment` trên `4922e206` · Ext‑1 phát triển · [Đăng ký công thức và ngưỡng](role_zset-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_zset.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_zset_ctrl.py) · [Kiểm thử công thức](../../../experiments/ext1_pair_replay/check_role_zset.py) · [GPU 0](role_zset.npz) · [GPU 1](role_zset_ctrl.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_zset_report.py) · [Chi tiết](role_zset.txt)

**Bác bỏ.** Mô hình tập lồng nhau đạt 71,544 mAP@all, kém z 6,470 [3,713, 9,840] điểm và kém đối chứng cùng độ tập trung 4,146 [2,467, 6,310] điểm ở cả 25 lớp. Không giữ làm phương pháp, không thử hệ số trung gian hay module bù.

## Điều gì thực sự khác trong hai giả định?

Với phân bố tên p của sketch và prior μ, sắp giảm theo r = p / μ. Lấy Aₖ gồm k tên đầu. Rút tập Aₖ với xác suất μ(Aₖ)(rₖ − rₖ₊₁), với r cuối sau danh sách bằng 0. Rút tiếp một từ theo μ có điều kiện trong tập đó sẽ tái tạo chính xác p. Lúc này có thể so hai giả định trên cùng một không gian và cùng một quan sát.

- z chia cho hằng μ nhỏ nhất bằng kỳ vọng của p_photo(Aₖ) / μ(Aₖ). Khớp vào một tập hiếm theo prior có giá trị lớn hơn cùng khối lượng khớp vào một tập phổ biến.
- MVP chỉ cần một tên của photo nằm trong tập của sketch. Điểm là kỳ vọng của p_photo(Aₖ). Vector sketch mới tại i bằng tổng theo j của μⱼ min(rᵢ,rⱼ). Vector photo là p_photo. Mỗi hình được mã hóa độc lập và ghép bằng một tích vô hướng. Không dùng ngưỡng hay tham số học.

Với V mục, sắp xếp một lần rồi cộng dồn tốn O(V log V) trên sketch và O(V) bộ nhớ ngoài bảng text. Không cần tạo ma trận V × V. Kiểm thử đã đối chiếu tính tổng trực tiếp, kỳ vọng trên tập, biểu thức của z, trường hợp hòa và tách một mục thành hai phần 13% và 87%. Chia prior theo tỷ lệ và giữ nguyên logit không làm thay đổi điểm MVP hay z đã bỏ hằng.

## Bằng chứng và giới hạn

| Cách đọc | mAP@all | P@100 | mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| B1 gốc |68,803|73,711|74,321|72,762|
| W₀ |74,587|76,090|77,284|76,186|
| B1 × W₀ |74,668|76,966|77,673|76,847|
| z |78,014|80,176|81,106|80,326|
| Tập phía sketch |71,544|77,861|79,559|76,861|
| Tập phía photo |51,633|57,194|58,632|56,790|
| Tổng min cổ điển trên p sketch |63,125|72,702|74,704|71,212|
| Chỉ đổi độ tập trung của sketch |75,690|80,752|81,998|80,102|

Cùng CLIP ViT-B/32, cùng RGB, 14.179 sketch và đủ 17.100 photo tính cả trùng. Cả bốn lần chạy mới giữ 33.121 từ và prior của z, không ảnh seen và không thống kê gallery. Dùng prior trong phép giải ngược tốt hơn chuyển đổi đều +8,419 [4,139, 13,813]. Đặt tập ở sketch tốt hơn đặt ở photo +19,911 [12,234, 27,858]. Cả hai ưu thế đều không đủ cho nhận định rằng sự kiện thuộc tập phù hợp hơn cơ chế của z.

Đối chứng độ tập trung dùng lũy thừa của r chọn theo từng ảnh để khớp phân kỳ Rényi bậc hai sau khi nhân μ và chuẩn hóa. Giải phương trình một biến, không chọn theo mAP. Trung vị số mũ 0,4093, sai số tỷ lệ moment tối đa 1,69 × 10⁻⁸. Đối chứng vẫn kém z 2,324 [1,157, 3,634] điểm @all, dù @200 tăng 0,892 [−0,177, 1,802]. Không chọn số mũ này hay tinh chỉnh tiếp. Khoảng 95% ghép 25 lớp, 5.000 lần seed 42, cố định gallery. Sai số evaluator tối đa dưới 1,79 × 10⁻⁷.

**Đánh giá novelty.** [Dubois, Prade và Smets, ISIPTA 2001](https://isipta01.sipta.org/proceedings/s019.pdf) đã mô tả phép chuyển thành độ khả dĩ với tổng min. Với prior hữu tỷ, bản có trọng số còn quy về tách các mục thành nhiều phần đồng khối lượng. Phần đặt ra ở đây là diễn giải [kernel cặp dương](https://arxiv.org/abs/2210.01883) trong cùng mô hình tập cho hai miền của [CLIP](https://proceedings.mlr.press/v139/radford21a.html). Công thức có thể làm đối chứng khoa học. Kết quả không đủ làm đóng góp thuật toán.

[Kiểm tra độ phủ và độ sâu sau khi loại MVP](role_zcover-plan.md).
