# Khi các tần số cùng dịch chuyển, tên nào được photo xác nhận?

## Quyết định trước khi đo

[FP đề cử](FP_ADMISSION_RESULTS.md) có ích cho ảnh đúng nhưng tăng cả ảnh sai. [Phân rã đảo hạng](INVERSION_TERMS_RESULTS.md) cho thấy 8,09 / 5,08 điểm mất ngay cả khi hai tên đã ưu tiên ảnh đúng. [Xóa thông tin vị trí](LAYOUT_ODDS_RESULTS.md) làm mất nhiều điểm. Chuyển sang photo để kiểm tra liệu có tách được bằng chứng của một vật thể nguyên vẹn khỏi các từ phụ thuộc vào các đặc tính còn lại khi hình bị phá. Không tiếp tục điều chỉnh danh sách sketch.

[Hu và cộng sự](https://conghui1002.github.io/DG-UCDIR_web/) dùng ảnh pha trong huấn luyện truy hồi khác miền. [Yang và cộng sự](https://arxiv.org/abs/2603.12711) kết hợp thông tin văn bản và pha. Dùng pha hay dùng CLIP với từ không đủ làm đóng góp. Ở đây thử một hiệu hai cặp có chung trung điểm để bỏ đáp ứng affine khi đọc photo, chấm trực tiếp không học và dùng đối chứng có cùng phổ. Không tuyên bố mới trước khi vượt đối chứng.

## Một cơ chế

Trên mỗi photo RGB 224 × 224, sau tiền xử lý cũ, gọi X là biến đổi Fourier 2D. Dịch tuần hoàn một nửa patch (16 pixel) theo từng trục a. Đặt θₖ = 2π 16 kₐ / 224, với k là chỉ số tần số. Trong điều kiện C, nhân X với exp(±i θₖ). Trong D, dùng exp(±i bₖ θₖ), với bₖ là dấu ngẫu nhiên độc lập giữa các cặp liên hợp, bằng nhau ở k và −k, dùng chung RGB. Cố định một trường dấu cho mọi photo và cả hai trục, numpy seed 42. D′ dùng trường tiếp theo làm đối chứng. Không cắt giá trị RGB trước CLIP để giữ đẳng thức, báo tỷ lệ ngoài miền. C dùng dịch chỉ số đúng, đối chiếu với FFT.

Từng bản giữ biên độ và phổ chéo các kênh. Với mỗi tần số, độ lớn của nhiễu so ảnh gốc bằng nhau ở C và D vì |exp(iθ)−1| không đổi khi đảo dấu θ. Hơn nữa C⁺ + C⁻ = D⁺ + D⁻ trên từng pixel do cos(θ) là hàm chẵn. Vì vậy mọi logit affine theo pixel có cùng giá trị trung bình. Hiệu logit trung bình CLIP giữa C và D đo phần đáp ứng phi tuyến. D vẫn có thể giữ một phần hình, làm thay đổi tương phản cục bộ, tạo ảnh kép hoặc đẩy giá trị ra ngoài miền. Không đồng nhất hiệu này với phân đoạn vật thể.

Lấy trung bình 4 vector B của mỗi điều kiện (hai dấu × hai trục), không chuẩn hóa lại. Tính phân bố c và d bằng softmax của logit trung bình trên cùng 32.875 từ, hệ số 90. Với hai phân bố, phần trùng lớn nhất có khối lượng min(cᵢ,dᵢ) trên từng từ. Khi loại phần trùng, phân bố còn lại bên C là rᵢ = max(cᵢ − dᵢ, 0) / TV(c,d). Nếu TV bằng 0 dùng c. Đây là phần dư của phép ghép cực đại trên ID từ, không coi phép toán là mới. Một sketch Q chấm q·r. Chỉ photo cần tiền xử lý bốn dịch và bốn bản phá. Không đổi sketch, không dùng ảnh khác.

## Bác bỏ

So với FP, P376, P376 gốc và tô, chỉ dịch C, chỉ phá D, dư D so D′, dư ảnh gốc so D và đúng dãy xác suất r phân lại theo thứ tự c. Nếu chỉ nhờ gộp bản dịch, chỉ nhờ độ tập trung hay chỉ cần trừ bản nhiễu, dừng. Cần hơn P376 và hai bản trên cả hai split với bất định ghép lớp ủng hộ, hơn C, đối chứng thứ tự và dư gốc, giảm mất trong nhóm C của [phân rã](INVERSION_TERMS_RESULTS.md). Phải kiểm tra cả các nhóm khác. Nếu C tự thắng thì không nhận lợi từ D. Không quét độ dịch, dấu hay trọng số.

Chạy qua training-free.ipynb trên A100 với CLIP ViT-B/32 đóng băng, cùng dữ liệu, giữ trùng, cùng evaluator KD-SBIR, mAP, P@K, trắng top 200, hạng đúng đầu tiên. Chấm lại từ pixel khi thay gallery và sketch, sai số tuyệt đối <2×10⁻⁴. Seed 42 cho xử lý hòa và bootstrap lớp 10.000 lần. Không đo TU-Berlin.
