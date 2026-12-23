# Chiếu attention theo thứ tự cố định đạt 78,145 mAP và trượt tiêu chí

18/12/2026 · research/ordered-spatial-projection tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Sketchy Ext‑1 phát triển. [Kế hoạch](ordered_spatial-plan.md) · [Một ảnh](../../../experiments/ext1_pair_replay/ordered_route.py) · [GPU và đánh giá](../../../experiments/ext1_pair_replay/ordered_spatial.py) · [Tổng theo lớp](ordered_spatial.npz) · [Kiểm tra đại số](../../../experiments/ext1_pair_replay/check_ordered.py) · [CPU](../../../experiments/ext1_pair_replay/ordered_spatial_report.py) · [Bảng](ordered_spatial.txt)

**Loại P.** So với [z gốc](refine_measure.md), P chỉ tăng 0,131 [−0,149, 0,410] điểm. Việc thay trực tiếp bằng phân bố cố định cho điểm cao hơn P, dù cải thiện của nó so với z cũng chưa ổn định. Không thay tham số hoặc thêm nhánh.

## Phép thử

[Khả năng chuyển tên giữa miền](route_transfer.md) và [phản chứng ở hai tên đầu](route_reversal.md) gợi ý các value có thể được đọc bằng một thứ tự tốt hơn thứ tự của CLS gốc. Với mỗi head, a là hàng attention của CLS đến 49 patch, f là logit ở cùng 49 key khi dùng truy vấn từ CLS ban đầu. Thay a bằng vector gần nhất theo khoảng cách Euclid có thứ tự phù hợp f. Những vi phạm tạo các khối có cùng giá trị trung bình. Giữ nguyên tổng attention từng head lên patch, cạnh CLS tự đọc, toàn bộ value, residual và MLP. P không có siêu tham số mới.

Đây là ứng dụng [phép chiếu đẳng điệu của Su, NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/eaf76caaba574ebf8e825f321c14ba29-Abstract.html) lên kết nối trong từng head của CLIP. Đầu ra qua cùng [cách chia căn prior](https://arxiv.org/pdf/2210.01883#page=19) như z. Chưa có bằng chứng cho giá trị riêng của thay đổi này.

| Sketch và photo | mAP | P@100 | Δ mAP so với gốc và CI95 |
|---|---:|---:|---:|
| NN, cả hai giữ CLS gốc |78,014|80,176|0|
| PP, can thiệp đã chốt |78,145|80,193|+0,131 [−0,149, 0,410]|
| PN, chỉ sketch |78,053|80,099|+0,039 [−0,169, 0,246]|
| NP, chỉ photo |78,116|80,277|+0,102 [−0,072, 0,259]|
| FF, lấy trực tiếp phân bố cố định |78,289|79,792|+0,275 [−0,894, 1,275]|
| UU, chia đều 49 patch |64,647|70,178|−13,367 [−18,004, −9,221]|

P vượt B1 +9,343 [5,727, 13,414], vượt B1 × W0 +3,477 [0,671, 7,158]. Hai mốc này không cô lập đóng góp của P, vì NN đã đạt 78,014. PP kém FF 0,144 [−0,945, 0,833]. FF là đối chứng, chưa thay thế mốc chính. FF gây giảm so NN ở camel 7,94 điểm và snail 4,88. Ở windmill và volcano FF lần lượt tăng 3,86 và 3,56.

Chia đều U làm giảm ở toàn bộ 25 lớp. Kết quả ủng hộ vai trò của phân bố vị trí khi đưa vào CLS. Tách hai thứ tự thay, P ở photo góp +0,097 và ở sketch góp +0,034. Hiệu hai miền +0,063 [−0,177, 0,298]. [Tính bất đối xứng của dự báo tên](route_asymmetry.md) vì thế không chứng minh được lợi thế về AP của việc sửa riêng photo.

## Kiểm tra

- Thang can thiệp đo bằng nửa tổng thay đổi tuyệt đối trên 49 hệ số mỗi head. P thay 0,0463 trên sketch, 0,0616 trên photo. FF thay tương ứng 0,1245 và 0,1269. Các số đo trên toàn hàng attention, gồm cạnh CLS giữ nguyên. Tỷ lệ năng lượng so với gốc sau trừ đều là 89,22% và 85,25% cho P.
- Nghiệm khớp vét cạn 224 bài toán nhỏ gồm cả đồng hạng. Trên toàn bộ ảnh, sai số kiểm tra điều kiện tối ưu và bảo toàn tổng trước làm tròn không quá 6,51 × 10⁻¹⁷. Sai khác khi dựng lại attention gốc dưới 4,10 × 10⁻⁷. Đối chiếu ảnh đơn tại các mốc với batch cho sai số tối đa 1,22 × 10⁻⁷. Bản NN và tệp z khớp từng truy vấn, gồm cả P@100 và cận hòa. Cận chênh bất lợi nhất do đồng hạng của PP trừ NN là +0,104, CI qua lớp vẫn chứa 0.
- Dùng chuẩn RGB ban đầu của ViT‑B/32, 14.179 sketch và 17.100 photo giữ đủ bản sao. Một lần trích xuất cho mỗi ảnh và cùng bộ token trước block cuối. Không dùng ảnh seen, thống kê gallery, biến đổi xám, biên, augmentation hoặc điều chỉnh điểm. Chiếu bằng công thức cực trị trên các đoạn có chi phí và bộ nhớ bậc hai theo 49 vị trí mỗi head. Bootstrap 25 lớp, 5.000 mẫu seed 42. Cùng tập phát triển cho thiết kế và đánh giá.

[Kiểm tra xem ưu tiên patch có truyền tới CLS hay không](route_delivery.md) dùng lại các đầu ra này.
