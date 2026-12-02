# Build an LLM From Scratch Course: Free or Paid? How Much GPU Time Do You Need? Which Path Ends at RLHF? (4 Routes Compared, From 6-Hour Videos to Stanford CS336)

You can build a small language model from scratch, including aligning it with RLHF, without paying for a course. The two most complete options are free: a six-hour PyTorch course published in September 2025 that runs from transformer basics to reward modeling and PPO, and Stanford CS336, whose lecture recordings and all five assignments stayed public after the Spring 2026 term ended in June. Almost everything else here is free or freemium too; the bill that can actually get large is GPU rental on the Stanford route, where a single B200-class card ran **$4.99–$7.49 per hour** across five providers as of March 28, 2026.

This guide compares the four paths worth your time, pinpoints where each one stops, and flags where people stall.

> **Quick picks**
> - Most readers: start with the 2025 freeCodeCamp course. Free, ends at RLHF with PPO, full code on GitHub.
> - Need a gentler ramp? The 2023 freeCodeCamp course first, then the 2025 one.
> - Want the serious, assignment-driven version? Stanford CS336. Materials free, but budget a few hundred dollars of GPU time.
> - Learn best from animation and plain Python? Inference Academy. Five free lessons (all onboarding); the build-it core sits behind its paywall.
>
> One gap none of these fill: the coding interview. If this project is ultimately about getting hired, that's a separate skill with its own prep market. **AlgoMonster** ($99/year or $189 lifetime as of October 2026) is the paid tool worth knowing about for that half. 👉 [See AlgoMonster's plans and free tier](https://algo.monster?fpr=li69)

## The four paths at a glance

| Path | Format & length | Where it ends | Prerequisites | Cost | Best for |
| --- | --- | --- | --- | --- | --- |
| Code an LLM From Scratch – Theory to RLHF (freeCodeCamp, Sep 2025) | 6-hr video, pure PyTorch, full code on GitHub | SFT, then reward modeling & RLHF with PPO; MoE layers along the way | Reads a PyTorch training loop comfortably | **Free** | The full modern pipeline in one pass |
| How to Build a Large Language Model from Scratch Using Python (freeCodeCamp, Aug 2023) | 6-hr video, Jupyter notebooks | Pretraining a GPT on OpenWebText; save, script, prompt | Python basics; linear algebra built up as it goes | **Free** | Gentlest ramp: bigram → attention → GPT |
| Stanford CS336: Language Modeling from Scratch (Spring 2026) | Lecture recordings + 5 public assignments | SFT + RL on math problems; optional DPO safety module | Fluent Python, PyTorch + memory hierarchy, college math, probability, prior ML course | Materials free; B200 rental **$4.99–$7.49/hr** (Mar 2026) | Doing the whole thing properly |
| Build an LLM from Scratch (Inference Academy) | 17 lessons, ~6 hrs, 13 animated diagrams; plain Python first | Free tier ends after the BPE tokenizer; Pro runs to a capstone GPT | Python; "high-school calculus helps" | 5 lessons free, rest Pro; price not verifiable from any source I could check | Visual, step-by-step learners |

## Code an LLM From Scratch (freeCodeCamp, 2025): the only free path that ends at RLHF

Vivek Kalyanarangan's course is the straightest line from "I sort of get transformers" to a model you've aligned yourself. Six hours, pure PyTorch: core transformer architecture, a trained tiny LLM, the modern efficiency pieces (RMSNorm, RoPE, KV caching), scaling up with mixed precision and logging, Mixture-of-Experts layers, supervised fine-tuning, then reward modeling and RLHF with PPO. The full codebase ships on GitHub, so every stage is runnable on your end.

Where you'll get stuck: it assumes you can already read a training loop. There's no ramp into PyTorch, and six hours covering everything from attention to PPO means the alignment section gets a fraction of the time the early architecture material does. Plan to run and modify the code rather than watch it like a series.

## How to Build a Large Language Model from Scratch (freeCodeCamp, 2023): the gentler on-ramp that stops at pretraining

Elliot Arledge's course, which its description says was inspired by Andrej Karpathy's from-scratch GPT material, takes the slow road, and it's a good road: character-level tokenizer, a bigram model, embedding vectors, dot products and matrix multiplication introduced before they're used, then self-attention, then a full GPT with positional encoding and multi-head attention, trained on OpenWebText. It finishes with saving and pickling the model, porting the code to a script, and prompting it for completions. Partway through it even switches from CUDA to a MacBook, which tells you the hardware bar is low.

The catch is the publication date. August 2023 means no RLHF, no MoE, and none of the components the 2025 course treats as standard, like RMSNorm, RoPE and KV caching. Treat it as the first half of a sequence, not the whole journey.

## Stanford CS336: the deep end, with a real GPU bill

CS336 is what "from scratch" means when Stanford says it. Percy Liang and Tatsu Hashimoto modeled it on operating systems courses that build an entire OS: you handle data collection and cleaning for pretraining, construct the transformer, train it, and evaluate it before deployment. The course page warns that the code volume is at least an order of magnitude higher than other courses', with minimal scaffolding. The Spring 2026 term ended June 3, and the lecture recordings are still up on the official YouTube playlist.

All five assignments are public on GitHub:

1. **Basics** — implement the tokenizer, model architecture and optimizer yourself, then train a minimal language model.
2. **Systems** — profile and benchmark that model, write your own Triton implementation of FlashAttention2, and build a memory-efficient distributed training version.
3. **Scaling** — query a training API and fit scaling laws to project how the model should scale.
4. **Data** — turn raw Common Crawl dumps into usable pretraining data, with filtering and deduplication.
5. **Alignment & Reasoning RL** — use SFT and reinforcement learning to train the model to solve math problems, with an optional second part on safety alignment methods such as DPO.

The prerequisites are real, not decorative: fluent Python, working PyTorch plus systems concepts like the memory hierarchy, college-level calculus and linear algebra, basic probability, and at least one prior ML course. If your PyTorch is shaky, don't start here. The AI policy captures the spirit: you may ask an LLM about low-level programming or concepts, but having it solve the assignment is prohibited, and the staff strongly encourage disabling autocomplete tools like Copilot and Cursor Tab.

Then the money. A course that makes you write your own FlashAttention2 assumes you'll rent real accelerators. Its self-study notes price a single B200 like this (rates as of March 28, 2026, and they move):

| Provider | B200 per hour | Notes |
| --- | --- | --- |
| RunPod | $4.99 | Cheapest of the five listed |
| Nebius | $5.50 | $3.05/hr preemptible tier |
| Modal | $6.25 | $30/month free credit; a course sponsor |
| Lambda Labs | $6.69 | — |
| Together | $7.49 | 8-GPU minimum |

The official advice is worth following exactly: prove everything correct on CPU first, then rent the number of GPUs each assignment recommends. Nebius's $3.05/hr preemptible tier and Modal's $30/month free credit are the two levers for keeping the bill down. Even the grading policy hints at the scale: partial work, it says, beats submitting nothing.

## Build an LLM from Scratch (Inference Academy): know exactly where the free tier ends

The pitch here differs from the video courses: write the BPE tokenizer, attention, GPT block, training loop and sampler in plain Python first, then map the same ideas onto PyTorch and modern pieces like RoPE, RMSNorm, SwiGLU and grouped-query attention. Thirteen animated diagrams carry the explanations, and the topics run through LoRA fine-tuning, a real data pipeline with dedup, and mixed-precision multi-GPU basics before an 18-minute capstone where you train, evaluate and explain your own small GPT.

Now the part that matters before you commit: of the 17 lessons, exactly five are free, totaling 79 minutes. What a language model is, the roadmap, environment setup, a math refresher, and writing a BPE tokenizer. The very next lesson, where token ids become batches and embeddings, is Pro. So is everything after it, including attention from first principles, the GPT block, autograd and the training loop, the 60-minute lab where you train a tiny GPT in pure Python, sampling with a KV cache, and the capstone. The free tier hands you a tokenizer; the paywall starts exactly where models start.

That creates a decision problem. You can't sample the core teaching before paying, and the Pro price is the one number in this guide I couldn't pin down from any current public source, so treat it as something to verify before buying. Its prerequisite line is refreshingly modest, though: Python, and "high-school calculus helps; the course teaches the rest."

## "From scratch" sometimes means apps, not models

One naming trap in this search: several popular results titled "build LLM applications from scratch" are a different product. A well-known open course in that genre runs 29 lessons and six projects over six weeks and, per its own materials, has been taught to 1,500+ professionals at Stanford, UCLA and the University of Minnesota. Tokenization and embeddings appear only as stepping stones toward semantic search, RAG pipelines, a from-scratch search engine, fine-tuning for generation, then quantization and local deployment. It states plainly that it's not for beginners. That's a worthwhile path if you want to build things on top of models. It won't teach you what attention does, and it's a different decision from the one you came here to make.

## FAQ

**How much math do I actually need?**
Less than the fear suggests, more than zero, depending on the path. The 2023 freeCodeCamp course builds the linear algebra up as it goes, from dot products to the 1/sqrt(dk) attention scaling, so pre-calculus comfort is enough. Inference Academy's own line is that high-school calculus helps and the course teaches the rest. CS336 is the outlier: it expects college-level calculus and linear algebra, basic probability and statistics, and a prior ML course.

**Do I need a GPU?**
For the tiny models in both freeCodeCamp courses, no. The 2023 course deliberately demos CPU versus CUDA performance and switches to a MacBook mid-course. CS336 is where rental money enters: $4.99–$7.49/hour for a B200-class card as of March 28, 2026, with the explicit instruction to get code correct on CPU before renting anything.

**Plain Python first, or PyTorch from the start?**
The courses split on this, and both work. Inference Academy builds everything in pure Python before showing the PyTorch mapping, which forces you to understand what autograd does for you. The freeCodeCamp courses live in PyTorch from the start, which gets you to modern training faster. Already comfortable in PyTorch? Start with the 2025 course. If PyTorch itself is the scary part, the plain-Python approach or the 2023 course's slow build-up will hurt less.

## The piece no LLM course covers: the interview

There's one gap none of the four courses fills, and it often motivates the search in the first place: the job. A from-scratch LLM is a strong portfolio project; the coding interview that follows tests a different skill, pattern recognition under time pressure.

AlgoMonster is an interview prep platform built by ex-Google engineers, organized around patterns instead of raw volume: roughly 230 problems mapped to the core patterns its materials claim cover about 90% of interview questions, delivered as text lessons with reusable code templates, a pattern flowchart and an AI-assisted in-browser IDE. Pro adds 3,000+ editorials and 500+ lessons across six courses. Its catalog has also grown into performance-oriented systems material, including modern C++ memory layout, CPU caches and latency, and concurrency with graded problem sets modeled on quant/HFT follow-ups. If CS336's systems assignment is what pulled you toward this topic, that overlap is real.

Plans, as shown on its pricing page on October 14, 2026:

| Plan | Price | Billing | What you get | Get it |
| --- | --- | --- | --- | --- |
| Free | $0 | None | Free content only | [Start free](https://algo.monster?fpr=li69) |
| Pro Yearly | **$99** (shown at 50% off) | Per year; no monthly plan | 500+ lessons across 6 courses, 3,000+ editorials, templates, flowchart, AI-assisted IDE | [See yearly pricing](https://algo.monster?fpr=li69) |
| Pro Lifetime | **$189** (shown at 50% off) | One-time | Same access, no renewals | [See lifetime pricing](https://algo.monster?fpr=li69) |

Three things to know before paying. There is no monthly plan, so real access starts at a year up front. Its terms page showed no refund, cancellation or renewal section when checked in October 2026, and users on its own forum report surprise yearly renewals; one said cancelling stopped only the next billing period without refunding the charge already taken, while others report getting refunds by emailing support@algo.monster. Prices also move with sales: a March 2026 third-party breakdown put the yearly plan between $119 and $299 and lifetime at $459, and its own blog has listed $119 for a plan the pricing page showed at $99, so treat any figure as that day's. Partner courses, like its Quant Interview Prep, sell separately. If you buy Yearly, calendar the renewal date the day you buy.

If you already know your DSA patterns and genuinely just want the LLM knowledge, skip it. If the interview is on your calendar and patterns are the gap, $189 once beats $99 renewing annually past the two-year mark. 👉 [Check AlgoMonster's current plans and free tier](https://algo.monster?fpr=li69)

## How to choose, in one line each

- Never written a training loop: the 2023 freeCodeCamp course, then the 2025 one. Total cost, $0.
- Working developer who wants the full modern pipeline, RLHF included, this month: the 2025 course with the GitHub codebase open beside it.
- In it for real rigor and can spend a few hundred dollars of GPU time over a couple of months: CS336's recordings and assignments, CPUs first.
- Learns best slowly, with diagrams: Inference Academy's five free lessons, verify the Pro price, then decide.
- The actual goal is the job: a course above for the project, AlgoMonster for the interview half.

Three checks before you start: confirm PyTorch installs and runs on your machine (CPU is fine for a tiny model); on the CS336 route, don't rent a single GPU hour until the code runs correctly on CPU; and anything with a yearly renewal, AlgoMonster included, gets a calendar reminder the day you buy.

👉 [Compare AlgoMonster's Pro plans or start on the free tier](https://algo.monster?fpr=li69) if the interview is the part that actually worries you.
