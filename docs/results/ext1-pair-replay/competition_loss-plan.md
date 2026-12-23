# Cạnh tranh trên photo có gây mất hạng của W0?

Ngày 17/12/2026, Sketchy Ext‑1 phát triển, `research/photo-competition-audit`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle T4. Chỉ chẩn đoán, tách khỏi nhánh thuần ảnh. Không thay evaluator, CLIP, 601 tên hay hai bộ prompt. Tính logits từng ảnh, lưu cache cho phép đối chiếu. Không chọn nhiệt độ. Nhãn chỉ đo sau khi tính điểm.

[Radford et al., ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) dùng softmax trên văn bản. [Liu et al., NeurIPS 2020](https://arxiv.org/abs/2010.03759) dùng log tổng mũ làm đại lượng năng lượng. Phần C ở [phân rã cũ](../lexical-rank-decomposition/README.md) tương ứng âm năng lượng chuẩn hóa dưới đây tới hằng số. Kiểm tra ở đây xét riêng W0 trên toàn hạng và phân biệt chiều đảo lẫn chi phí còn chung, không dùng các điểm hệ cũ để so.

Gọi q là phân bố từ của sketch, x là 601 logit photo đã trừ trung bình trên từ trong chính ảnh ấy. Đặt N = log Σ qᵢ exp(xᵢ), D = log Σ exp(xᵢ). Log W0 = N − D. Trừ trung bình để bất biến với hằng số cộng. Đo lại chính xác bằng float64 theo thứ tự W = N − D và N, đối chiếu W với W0 evaluator gốc. Việc bỏ D chỉ là đối chứng. Không thay điểm trong hệ thực.

Mỗi cặp sai trước đúng nhận 1/(P r) với P là số photo đúng, r là hạng ảnh đúng, tính riêng tại từng đầu. Mất W trừ mất N gồm cặp chỉ W sai, trừ cặp chỉ N sai, cộng chênh trọng số trên cặp cùng sai. Tách hai nhóm chỉ sai một phía theo việc từ đứng đầu photo đúng có trùng từ đóng góp nhiều nhất của cặp sketch và photo đúng hay không. Kiểm lại tổng chính xác với AP và đối chiếu thứ tự ban đầu. Chưa có chú thích vật thể nên không suy từ khác là nền.

Chỉ tiếp tục giả thuyết D gây hại hệ thống nếu N hơn W ít nhất 1,5 điểm và cận dưới 95% dương. Dùng bootstrap 5.000 lần ghép theo 25 lớp, seed 42, gallery cố định. Nếu trượt, không chỉnh hệ số. Nếu qua vẫn chỉ là chẩn đoán, cần cơ chế biểu diễn và so sánh tương ứng. Không so 73,50 trung bình nhiều tập với Ext‑1.
