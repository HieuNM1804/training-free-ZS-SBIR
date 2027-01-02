# Self-self attention trước FP

[ClearCLIP](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06346.pdf), [GEM](https://openaccess.thecvf.com/content/CVPR2024/papers/Bousselham_Grounding_Everything_Emerging_Localization_Properties_in_Vision-Language_Transformers_CVPR_2024_paper.pdf) và [SCLIP](https://arxiv.org/abs/2312.01597) gợi ý so khớp patch trong cùng không gian. Giả thuyết cho SBIR là các liên kết này giúp FP gộp nét vẽ đúng hơn.

Mỗi head cuối dùng 49 patch gốc. Thay `aV` bằng `aAV`, giữ trọng số a và value không bias của FP. A là softmax theo hàng của XYᵀ/8 với bias CLIP. Thử QK, QQ, KK, VV, (AQQ+AKK)/2 trên sketch, photo hoặc cả hai. I tái lập FP. Đối chứng hai phía giữ đường chéo, chia đều phần còn lại.

[Quy ước](GOAL.md). So Δ với FP, QK và đối chứng. Dừng nếu không đạt +5 mỗi split. Đây là kiểm tra cơ chế cho retrieval.
