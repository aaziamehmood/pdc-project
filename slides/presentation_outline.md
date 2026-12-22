# Presentation Outline
*(aim for ~12-15 slides for a typical 10-12 min semester-project slot; timings below assume ~12 min total)*

**1. Title slide** (15s)
- Project title, your name, course, date
- One-line hook: "How do you train a neural net that doesn't fit on one GPU — and what happens when the usual fixes trade accuracy for speed without telling you?"

**2. The paper** (45s)
- Ovi (2025), arXiv:2505.12832 — citation + 1-sentence summary
- Why this paper: real, current (2025/2026), empirically grounded, directly actionable
- State plainly: no official code release — everything shown today is our own reimplementation from the paper's description

**3. The three strategies, visually** (90s)
- One diagram per strategy (reuse/adapt the mental model, don't just restate names):
  - DDP: full model copied to every GPU, gradients averaged each step
  - FSDP: model *sharded* across GPUs — less memory, more communication
  - Parameter Server: workers compute, one server applies — sync (wait for everyone) vs async (first one in wins)
- Keep this slide mostly pictures, minimal text

**4. What the paper found** (60s)
- Headline numbers: FSDP up to 5.8x slower than DDP despite memory savings; async PS ~28% faster but up to 17 points less accurate
- Flag the gap: "async PS has no dial — it's all-or-nothing"

**5. Our reproduction setup** (45s)
- Table: paper's hardware (A100/A10G cluster) vs. ours (Kaggle 2xT4 for DDP/FSDP, local VM multiprocess for PS)
- Same models, same datasets (CIFAR-10, MNIST) — be explicit that we did NOT change the task, only the scale

**6. DDP vs FSDP — our results** (90s)
- Bar chart: `report/figures/ddp_vs_fsdp_time.png`
- Bar chart: `report/figures/ddp_vs_fsdp_memory.png`
- One sentence: did the *relative* trend match the paper, even though absolute numbers differ (different GPUs)?

**7. Parameter Server baseline — our results** (60s)
- Scatter plot: `report/figures/ps_sync_vs_async_tradeoff.png`
- State the speed/accuracy trade-off we observed, compared to the paper's

**8. The gap we're targeting** (30s)
- Restate crisply: "Async is faster but you lose accuracy, and there's no way to dial that back — until now"

**9. Our improvement: staleness-bounded async PS** (90s)
- The formula (keep it to one slide, use the box from the report's Section VI-B)
- One sentence on *why* this is a reasonable fix (soft penalty instead of hard cutoff — simple to implement, directly targets the mechanism that causes the accuracy loss)

**10. Ablation results** (90s)
- `report/figures/ps_staleness_ablation.png`
- Point at the "knee" in the curve: the `k` value where most accuracy is recovered at minimal speed cost
- Be honest if the result is messier than hoped — a clearly described negative/mixed result is still a good result for a semester project

**11. Limitations** (30s)
- Different GPU generation (T4 vs A100) — relative trends comparable, absolute times are not
- Single-machine PS simulation — no real network latency, so our staleness numbers are likely a lower bound on a real cluster's

**12. Conclusion + what we'd do with more time** (30s)
- One-sentence summary of what reproduced, what didn't, and the headline improvement result
- Future work: combine with gradient compression (PacTrain-style), test on a real multi-machine cluster, try a hard-cutoff variant

**13. Questions** 

---
### Speaker notes reminders
- Have the live repo open in a browser tab in case someone asks to see the code.
- Know your actual numbers cold before presenting — don't read `[RESULT]` placeholders out loud; fill every one in first.
- If asked "why didn't you match the paper's exact hardware," the honest answer is the right one: free GPU tiers don't offer A100s, and the point of the exercise is testing whether the *relative* findings generalize, which is itself a meaningful reproducibility question.
