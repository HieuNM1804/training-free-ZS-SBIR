# Hiệu ứng khi tách QuickGELU có bền với cách phân rã không?

19/12/2026 · Ext‑1 phát triển · `research/ffn-output-null` trên `4922e206` · T4, ViT‑B/32 khóa. [Kế hoạch](role_parity-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_parity.py) · [CPU](../../../experiments/ext1_pair_replay/role_parity_report.py) · [Bảng](role_parity.txt) · [Đối chứng sau thử nghiệm](../../../experiments/ext1_pair_replay/role_paritybasis.py) · [Bảng ghép](role_paritybasis.txt) · [Đo trước và sau kích hoạt](role_ffnnull.md).

Giữ nguyên residual R trước MLP cuối. Gọi a là đầu vào QuickGELU, F là CLS sau block. Tách phần lẻ O = Wout(a/2) và phần còn lại E = F − R − O gồm cả bias. Chiếu tuyến tính hai phần qua phép trừ trung bình kênh, hệ số LayerNorm rồi ma trận CLIP. Cosine trung bình là −0,994 ở sketch và −0,993 ở photo. Sau khi trừ trung bình từng miền để chẩn đoán, giá trị vẫn là −0,964 và −0,958. Khi tính mAP luôn chạy lại LayerNorm đầy đủ và giữ nguyên z.

| Thành phần tại ảnh gốc | mAP khi xóa phần còn lại | mAP khi lấy phần còn lại từ cùng một ảnh cho |
|---|---:|---:|
| Chỉ R |73,711|75,904|
| R và O |7,466|26,500|
| R và E |8,819|45,406|
| Đủ cả ba |78,014|78,014|

**Bác bỏ việc cắt nhánh.** So với chỉ giữ R, cả MLP thêm +4,303 mAP [1,666, 7,298] nhưng thay đổi tỷ lệ thắng ảnh nguồn so với 99 nguồn khác cùng lớp là −0,034 điểm phần trăm [−0,673, 0,621]. Khi thay cả O và E từ cùng một ảnh, thiệt hại là 2,110 mAP [0,691, 3,518].

Đối chứng hậu nghiệm dùng cùng chu trình seed 42 trong từng miền với [cách tách trung bình patch và phần dư](role_writecycle.md). Tương tác bằng điểm gốc cộng điểm thay cả hai trừ hai điểm thay riêng. Hai cách cho mAP ở hai đầu trùng đến 0,00001 điểm, nhưng tương tác là 82,012 và 1,263. Chênh 80,749 [72,196, 88,522] là hiệu của hai tương tác, không phải mức tăng truy hồi. Chuyển một vector từ phần đầu sang phần sau giữ nguyên tổng nhưng có thể đổi mạnh hai trạng thái lai. Không đủ căn cứ quy lỗi cho một thành phần cụ thể. Bootstrap ghép 25 lớp, 5.000 lượt seed 42, điều kiện trên gallery và một chu trình. Thay từ ảnh khác chỉ phục vụ phân tích.
