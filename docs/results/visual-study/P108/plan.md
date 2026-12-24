# P108 · Một tín hiệu chung đi vào quyết định chọn vị trí như thế nào?

Khóa trước lần chạy Ext‑1 ngày 24/12/2026, nhánh research/visual-readout-separation từ 11d2661a. Mọi kết quả ở đây là phát triển. Không mở tập khác. Không dùng text, ảnh seen hay số liệu từ miền khác để chọn cách sửa.

## Lỗi và dự đoán có thể sai

Khi tắt MLP cuối, ảnh thật tăng 5,398 điểm, riêng sketch giảm 0,782 với CI95 qua 0. Cắt cạnh attention → MLP cuối ở sketch làm hỏng 13,52 tỷ cặp và giảm AP ở 25/25 lớp [P107](../P107/paired.json). Đầu ra CLS phụ thuộc mạnh vào việc MLP xử lý chính cập nhật attention vừa nhận. Điều đó chưa chứng minh nhiễu nằm ở attention. Ở phép đọc 49 patch trước CLS cuối, thí nghiệm lịch sử e04f01ef lại cho thấy MLP 11 tăng 7,26 điểm sau khi attention 11 làm giảm 4,97 điểm. Vì vậy cần kiểm tra riêng phần MLP giúp truyền nội dung và phần làm lệch vị trí, giữ nguyên các cập nhật khác.

**Giả thuyết.** Thông điệp MLP 11 chung cho 49 patch không mang thông tin về vị trí. Tuy nhiên LN1 của block 12 nhân nó với 49 nghịch đảo độ lệch chuẩn khác nhau. Qua từng head, chính số hạng này có thể quyết định vị trí được ưu tiên, nhất là khi nội dung ảnh ít biến đổi trên nhiều patch. Nó có thể là tín hiệu hữu ích về hình dạng. Trường hợp đó bác dự đoán loại nó có lợi.

Gọi xᵢ = hᵢ + mᵢ là residual patch sau attention 11 và MLP 11. C trừ trung bình theo kênh của một token, rᵢ = (mean(Cxᵢ)² + ε)^−½ với bình phương **trước** khi lấy trung bình. Dấu gạch ngang chỉ trung bình trên 49 patch riêng ảnh. Với γ, β của LN1 block cuối và q₀ lấy từ CLS đầu vào có vị trí như đối chứng fixed-prefix,

    zᵢ = rᵢ γ ⊙ Cxᵢ + β
    dᵢ = (rᵢ − r̄) γ ⊙ C(m̄)
    aₕ = softmaxᵢ(q₀ₕᵀ Wₖₕ (zᵢ − dᵢ)/√64)
    f = unit(Proj(γpost ⊙ C(Wₒ concatₕ ∑ᵢ aₕᵢ Wᵥₕ zᵢ)))

Thay đúng một số hạng ở K, giữ rᵢ gốc, giá trị V, tất cả patch và cosine. Áp dụng đối xứng với sketch và photo. Không đổi nhiệt độ, không siêu tham số tự do. Nếu mọi r bằng nhau hoặc C(m̄) bằng 0 thì trùng đối chứng. Phần thay đổi logit có hạng tối đa một mỗi ảnh. Nó giữ bất biến với phép cộng một hằng số theo kênh vào m và trừ khỏi h. Không suy ra bất biến với chuyển m sang h bằng một vector tùy ý. Việc định nghĩa m theo đầu ra MLP đã khóa cả bias. Nếu C(m̄) khác 0 thì đây vẫn là hiệu ứng chung của m trên một đường tính, không chứng minh nguồn là nền.

## Tiền lệ và nguy cơ trùng

Tra 24/12 với các cụm CLIP patch attention norm bias LayerNorm common token, second-order effects CLIP MLP, training free norm token pruning, CLIP attention redistribution, TraceCLIP. Ba nguồn trực tiếp gồm

1. [Gandelsman và cộng sự, ICLR 2024, phần 3–4](https://arxiv.org/abs/2310.05916) phân rã cập nhật CLS thành đóng góp từ patch và head. Chỉ dùng phép đọc tuyến tính thị giác, không lấy tên, head được gán nhãn hay trung bình từ ảnh khác.
2. [Gandelsman và cộng sự, ICLR 2025](https://openreview.net/forum?id=GPDcvoFGOL) truy tác động MLP qua attention sau. Ở đây can thiệp hữu hạn vào riêng K và riêng V, đo sai thứ hạng trong truy hồi ảnh. Không nhận việc truy đường MLP là đóng góp.
3. [Is CLIP Cross-Eyed?, COLM 2026, mục 5.2](https://arxiv.org/pdf/2604.05971) phân phối lại khối lượng CLS lên 49 patch. Tái lập AR giữ residual và MLP. Đối chứng FP kế thừa bộ đọc fixed-prefix zero-data nội bộ d1c724f3 tại tf_sbir/static_patch_read.py. Không dùng bộ đọc có mốc ảnh seen.

[TraceCLIP](https://arxiv.org/abs/2607.26107) dùng các phần ghi vào CLS cho quan hệ không gian và dự đoán dày. [Bifocal, phụ lục D.1](https://arxiv.org/pdf/2610.18399) là rủi ro gần hơn về norm, tách liên hệ giữa độ lớn, hướng patch và attention để chọn token. P108 không khớp hồi quy vào norm, không bỏ patch. Phân rã nội bộ 055d7a11 đã chỉ ra nghịch đảo mẫu số nhân trường chung ở lớp đầu. 3da6a1c6 thử bỏ toàn thông điệp MLP trên QK và V cho một đầu ra khác, không dùng điểm đó chấm giả thuyết. **Chỉ còn** việc cô lập tích của thành phần không đổi theo không gian của một nguồn xác định với mẫu số thay đổi, đo nó trên cả hai đường vào cùng head và ràng buộc bằng biến động xếp hạng là ứng viên đóng góp. Nếu không hơn đối chứng cùng điều kiện, kết thúc ý tưởng.

## Ma trận thử nghiệm và điều kiện đóng

16 hàng độc lập có cùng đầu vào và cùng điểm cosine. Không cộng/trộn đầu ra. CLIP gốc, FP, AR, FAR (AR thay q bằng q₀), NP (đầu đọc tuyến tính như FP nhưng dùng q tự nhiên), PRE (bỏ MLP cuối hai phía). B_K là hàng chính, Q_K và P_K là hai phía riêng so với FP. B_V và B_KV đưa đúng d vào V hoặc cả hai. PERM hoán vị 49 vị trí d theo seed 42, giữ đúng độ lớn mỗi head. RMS khôi phục độ lớn logit đã trừ trung bình của FP sau khi trừ d. OLD thay m̄ bằng h̄. NO_K và NO_V bỏ toàn bộ phần m trong K hoặc V, cố định mẫu số. Không chọn hàng điểm cao sau khi xem.

Tách từng bước CLIP → AR → FAR → FP và CLIP → AR → NP → FP. So từng hàng với CLIP và đối chứng sát nhất. Tách ΔAP theo hạng CLIP gốc với cùng mẫu số. Với cùng bộ ba, lấy đối thủ duy nhất sát trên và dưới theo cosine, loại hòa không xác định, chia dải hạng 1–200, 201–1000, sau 1000 và biên tuyệt đối ≤10⁻⁵, ≤10⁻⁴, lớn hơn. Báo nhóm CLIP sai nhưng FP đúng và cả hai sai, rồi đảo vai trò so theo hạng FP. Dùng thêm NP để phân tầng các lỗi FP, kiểm tra thay đổi biên thô, đúng thành sai, sai thành đúng và hòa. Không chọn bộ ba theo chính hiệu ứng B_K.

**Giữ** khi B_K đạt ≥+2,0 mAP@all so FP và mọi đối chứng mạnh cùng điều kiện đã tái lập, cận dưới CI95 ghép lớp dương, vẫn tăng khi bỏ từng lớp, ảnh đúng vào 200 nhiều hơn ra và số cặp sửa vượt hỏng. Dự đoán riêng là B_K tốt hơn PERM và B_V với CI95 dương, RMS còn tăng so FP, hiệu ứng không chỉ do độ sắc softmax. Kiểm tra B_K so OLD và NO_K trước khi kết luận riêng về nguồn MLP. Không đủ điều kiện thì dừng, không cứu bằng cách đổi hệ số. Nếu chưa tái lập được FP xấp xỉ 69,159 thì điều tra trước khi công bố chênh lệch. FP cũ dùng lô sketch và là mốc định hướng.

## Quy trình

CLIP ViT-B/32 khóa, một lượt từ RGB, 12 block, không gradient, 1 sketch, photo batch 64, giữ trùng, không thay pixel. Cùng hai T4, sandbox, tách truy vấn chẵn lẻ trong evaluator, KD-SBIR gốc như P107, n=14.179 × 17.100. CI95 10.000 lần seed 42 theo lớp. Kiểm tra A–B–A, lặp khởi động, hoán vị và thay số photo, từ chối hai sketch. Ghi chính xác mọi sai khác KD khi hòa, không tự chứng nhận thứ hạng tuyệt đối. Không dựa vào kết quả một nửa để quyết định.
