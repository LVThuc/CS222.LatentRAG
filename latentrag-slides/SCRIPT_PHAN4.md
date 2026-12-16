# Kịch bản thuyết trình — Phần 4: Metrics & Thực nghiệm

Khớp trực tiếp với **Slides 15–20** trong `LatentRAG_Seminar.pdf` (thời lượng ~4–5 phút).

---

## Slide 15 — Chuyển vào Phần 4 (~10 giây)

> Ở phần 3, tụi mình đã đi qua kiến trúc giúp LatentRAG đẩy cả suy luận lẫn retrieval vào latent space. Câu hỏi quan trọng nhất bây giờ là: nén mạnh xuống chỉ còn 4 thought tokens và 16 subquery tokens như vậy thì chất lượng có bị tụt không, và thực tế nhanh hơn bao nhiêu? Phần 4 sẽ trả lời bằng các kết quả thực nghiệm.

---

## Slide 16 — 4.1 Experimental Setup & Evaluation Metrics (~45 giây)

> Trước tiên là setup thực nghiệm. Tác giả đánh giá trên **7 bộ QA benchmarks** với cùng corpus Wikipedia 2018, mỗi lượt lấy top-3 docs và tối đa 4 turns — gồm **3 bộ single-hop** (NQ, TriviaQA, PopQA) và **4 bộ multi-hop** (HotpotQA, 2Wiki, MuSiQue, Bamboogle).
>
> Về model: LLM backbone là họ **Qwen2.5** (mặc định 7B, có scale xuống 3B và lên 14B), học từ trajectories trên NQ + HotpotQA của hai teacher là **Search-R1** (ký hiệu $\diamond$) và **AutoRefine** (ký hiệu $\triangle$). Bên retrieval, paper test trên tới **5 dense retrievers nhỏ hơn 1B**, mặc định là `Qwen3-Embedding-0.6B`, đo trên 1 GPU NVIDIA H100.
>
> Về metrics bên phải, tác giả chia làm 2 trục:
> - **Trục chất lượng:** **Exact Match (EM)** làm chỉ số chính; kèm **Retrieval Success** (tỷ lệ câu lấy được doc chứa ground-truth answer) và **Retrieval Overlap** (tỷ lệ docs trùng với teacher Search-R1 để đo mức độ imitate).
> - **Trục hiệu năng:** **Latency** (Avg, P95, P99) trên cả Hugging Face Transformers lẫn vLLM, và **số forward passes tuần tự** — metric độc lập phần cứng phản ánh đúng chi phí decoding.

---

## Slide 17 — 4.2 Main Results: EM vs. Latency trên Multi-hop QA (~45 giây)

*(Chỉ vào Figure 1 trên slide)*

> Đây là hình tổng quan nhất của bài báo trên 3 bộ Multi-hop QA: **HotpotQA, 2Wiki và MuSiQue**. Trục ngang là latency (càng sang trái càng nhanh), trục dọc là Exact Match (càng lên trên càng cao) — nên góc lý tưởng là **góc trên bên trái**.
>
> Mọi người thấy rõ hai điểm cực ấn tượng:
> 1. Các điểm **LatentRAG** đều nhảy vọt sát sang bên trái, kéo độ trễ từ mức **13–22×** của Search-R1/AutoRefine xuống chỉ còn **1,7–2,1×** so với Naive RAG — trong khi **EM tương đương hoặc cao hơn** trên cả 3 bộ.
> 2. Nhìn vào biểu đồ tròn (pie chart) bên cạnh: ở Search-R1 và AutoRefine, hai phần màu xanh lá (Thought) và xanh dương (Subquery) chiếm gần hết thời gian; sang LatentRAG, hai lát này co lại gần như biến mất.

---

## Slide 18 — 4.3 Kết quả 7 Benchmarks, vLLM & Parallel Decoding (~1 phút 15 giây)

> Đi vào con số trung bình trên toàn bộ **7 benchmarks** ở bảng trên bên trái:
> - **Naive RAG** chỉ đạt **25,67% EM** ở 359 ms.
> - **Search-R1** kéo EM lên **42,47%** nhưng trả giá bằng **5.372 ms**. **LatentRAG** học từ Search-R1 đạt **43,46% EM** (+0,99 điểm) mà chỉ tốn **593 ms** — giảm **89% latency**.
> - Tương tự với **AutoRefine**: từ 4.827 ms xuống **512 ms (−89%)**, EM tăng từ 42,73% lên **43,79%**. Xu hướng này giữ nhất quán trên cả 5 retrievers — ví dụ với `jina-v5-nano`, LatentRAG đạt **44,86% EM ở 454 ms (−90,1%)**.
>
> Một câu hỏi rất thực tế là: *"Search-R1 chậm do chạy Hugging Face thuần, bật **vLLM** lên thì sao?"* — nhìn sang biểu đồ cột ngang bên phải (Table 12):
> - Bật vLLM kéo Search-R1 từ 5.372 ms xuống **1.506 ms** (và bật thêm Speculative Decoding với draft model 0.5B lại chậm lên **1.738 ms** do overhead draft/verify).
> - Thế nhưng **LatentRAG chạy Hugging Face thuần chưa tối ưu serving** đạt **593 ms** — vẫn nhanh hơn Search-R1 trên vLLM **2,5×**, và tail latency **P99 giảm tới 3,3×** (từ 2.899 ms xuống 886 ms). Trong 4.779 ms tiết kiệm được, **82,1%** đến từ latent thought (4.021 → 98 ms) và **14,0%** đến từ latent subquery (803 → 133 ms).
>
> Cuối cùng ở bảng dưới bên trái — **Parallel Decoding trade-off**: không decode chỉ cần **11,7 forward passes** (so với **169,4 passes** của Search-R1). Khi cần xuất toàn bộ text suy luận để audit/giải thích, bật parallel decoding lên tốn **52,8 passes (1.970 ms)** — vẫn giảm **63,3% latency**, nhanh hơn Search-R1 tới **2,7×**.

---

## Slide 19 — 4.4 Scaling: Retrieval Model Size & LLM Size (~45 giây)

*(Chỉ vào Figure 3 trên slide)*

> Tiếp theo là khả năng mở rộng theo hai chiều: kích thước retriever (trái) và kích thước LLM (phải).
> - **Scale Retriever (0.6B → 4B → 8B):** EM tăng đều từ **43,46% lên 45,76%**, nhưng đường latency gần như phẳng (**512 → 554 ms**). Nâng cấp retriever mạnh hơn gần như miễn phí về độ trễ.
> - **Scale LLM (3B → 7B → 14B):** Lợi thế EM rõ nhất ở **3B (+5,13 điểm: 35,59% vs. 30,46%)**, lên 14B thì hai bên tiệm cận nhau (45,11% vs. 45,42%). Nhưng khoảng cách latency lại càng mở rộng: ở 14B, Search-R1 vọt lên **6.041 ms** do decoding nặng, còn LatentRAG vẫn giữ ở **772 ms** — nhanh hơn **7,8×**.

---

## Slide 20 — 4.5 Ablation Study & Cross-Retriever Adaptation (~1 phút 10 giây)

> Slide cuối cùng kiểm chứng từng thành phần thiết kế trong LatentRAG.
>
> **Bên trái — Ablation Study (Table 5)** cho thấy 3 điểm then chốt:
> 1. **KL loss > Cosine & InfoNCE:** KL đạt cao nhất (**43,46% EM, 61,27% Success**). Cosine có Overlap với teacher cao nhất (**68,3%**) nhưng EM thấp hơn (42,55%) — chứng tỏ ép bám quá sát teacher làm hạn chế capacity; còn InfoNCE (41,86%) dễ bị nhiễu bởi pseudo-docs.
> 2. **Pretrained retriever prior:** Bỏ retriever đi (dùng thẳng LLM tạo vector truy vấn) làm EM tụt **−1,61 điểm** (41,85%) → inductive bias của retriever vẫn rất quan trọng.
> 3. **Vai trò của $\mathcal{L}_{\mathrm{dec}}$:** Dòng cuối cùng — bỏ decoding loss làm EM tụt sâu nhất (**43,46% → 40,61%, giảm 2,85 điểm**) dù Retrieval Success gần như không đổi (60,64%). Chứng minh $\mathcal{L}_{\mathrm{dec}}$ không chỉ để hiển thị giải thích, mà đóng vai trò **regularizer ép 4 latent thought tokens học suy luận thực sự**.
>
> **Bên phải — Cross-Retriever Adaptation (Tables 3 & 4):** Khi đổi retriever từ Qwen3 sang Jina, có phải train lại toàn bộ LLM không? Không — chỉ cần freeze cả LLM lẫn retriever và finetune riêng lớp projector nhỏ $\mathrm{Proj}_{\mathrm{ret}}$ là đạt **44,43% EM** (gần sát train from scratch 44,79%, cao hơn Search-R1 Jina 43,99%). Thậm chí chỉ với **5.000 câu hỏi synthetic từ Wikipedia** vẫn đạt **41,69% EM** (so với 20,39% nếu train từ đầu, giữ ~93% hiệu năng).
>
> *(Câu chuyển sang Live Demo)*
> Đó là toàn bộ kết quả trên cụm H100 trong bài báo. Ngay sau đây, tụi mình sẽ chuyển sang phần **Live Demo** chạy trực tiếp cả Search-R1 (7B) và LatentRAG (7B) trên toàn bộ 21 triệu đoạn văn Wikipedia chỉ với 1 GPU 24 GiB để mọi người thấy trực tiếp độ chênh lệch tốc độ.

---

## Bonus — Ghi chú nhanh phòng Q&A (nếu bị hỏi vặn)

1. **Sao chỉ có 4 thought tokens sinh song song mà vẫn ngang autoregressive CoT (~122 tokens)?**
   - 4 special tokens đi qua đủ **28 layers** với causal attention (không độc lập, vẫn attend đầy đủ lên question + docs + các thought token trước) và lưu vào KV cache cho bước sau.
   - Mỗi vector là **3,584-dim continuous (`bf16`)**, bỏ hết chữ rào đón ngữ pháp thừa của text CoT; **LogitLens (Fig. 7)** cho thấy 1 latent token chứa thẳng cả cụm concept như `William Goldman`, `nationality`.
   - **`\mathcal{L}_{\mathrm{dec}}`** lúc train ép 4 vectors reconstruct nguyên văn đoạn text CoT (~120 tokens) → tạo semantic bottleneck thực thụ (bỏ đi tụt −2,85 EM).
   - Multi-hop QA chủ yếu là xác định bridge entity + `[Docs]` vẫn là text trong context + có riêng 16 latent subquery tokens lo phần truy vấn.
2. **Giới hạn của LatentRAG là gì?**
   - 1 prefill pass có **constant depth (28 layers)** → hợp với *knowledge-intensive multi-hop QA*, nhưng **không thay được autoregressive CoT** (hoặc autoregressive latent kiểu Coconut) trên các bài toán toán học/coding đòi hỏi chuỗi suy luận logic sâu nhiều bước.
   - Ở **14B**, Search-R1 bắt đầu nhỉnh nhẹ EM (45,42% vs. 45,11%), và Appendix E.10 ghi nhận latent space đôi lúc kém hơn ở *precise lexical output* (đúng ý nhưng lệch chữ nên mất điểm EM).
