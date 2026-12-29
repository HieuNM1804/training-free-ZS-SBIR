# P876 · Hiệu ứng của CLS và patch qua sáu cách đọc

Mẫu P871. A là thay đổi do CLS tự đọc, B là thay đổi do bù phần attention cho patch. Ở S0 trước out_proj, biên AB trừ BA đã dương 0,0329 / 0,0298. Riêng biên AB âm ở S3 khi nối các hiệu ứng từng head sau MLP và dương ở S4 khi cộng chúng. S5 can thiệp đồng thời tái lập P875 trong 0,000065 mAP. Các hiệu ứng chưa phải biểu diễn toàn ảnh. [Kế hoạch](plan.md) · [Sáu bước](effects.csv) · [So sánh ghép lớp](contrast.csv).
