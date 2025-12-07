# Lab 3.3: Summarizer in Action

## Introduction

Welcome to Lab 3.3! You've learned about text representations (Lab 3.1) and pipeline APIs (Lab 3.2). Now you'll dive deep into **Seq2Seq Transformers** for text summarization. You'll use real news articles and explore how generation parameters (beam search, temperature, length penalties) dramatically affect summary quality.

**The Big Idea:** Summarization is transformation (long text → short text), not generation (prompt → new text) or classification (text → label). This requires Encoder-Decoder architecture.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Apply Seq2Seq models (T5, BART, PEGASUS) to real summarization tasks
- Understand autoregressive generation as probabilistic sampling
- Control generation quality through beam search and length parameters
- Compare different Transformer models on speed and quality
- Evaluate summaries using ROUGE metrics
- Match architecture type to task requirements (Encoder vs Decoder vs Seq2Seq)

---

## Getting Started

### Prerequisites

Before beginning this lab, ensure you have:
- Completed Labs 3.1-3.2 (representations + pipelines)
- Understanding of Transformer architectures
- Python 3.9+ installed
- 10GB free disk space (for models + dataset)
- Stable internet connection (models + dataset download)
- GPU recommended but not required (CPU 3-5x slower)

### Setup Instructions

**Local Setup:**

```bash
cd lab3_3_summarizer
pip install -r requirements.txt
jupyter notebook lab3_3_summarizer.ipynb
```

**Note:** First run downloads ~3-4GB (models + CNN/DailyMail dataset), takes 5-10 min

---

## Lab Structure

### Exercise Overview

You'll build a summarization system that:
1. Loads real CNN/DailyMail news articles
2. Compares three Seq2Seq models (T5, BART, PEGASUS)
3. Experiments with generation parameters
4. Evaluates output quality with ROUGE scores
5. Makes production trade-off decisions

**Real Dataset:**
- CNN/DailyMail news articles
- 10 test articles (500-800 words each)
- Human-written reference summaries
- Industry-standard benchmark

**Three Models:**
1. **T5-small** - Fast baseline (~2s per article)
2. **BART-large-cnn** - Better quality (~6s per article)
3. **PEGASUS-cnn** - Best quality (~8s per article)

---

## Key Concepts

### 1. The Three Transformer Families

**Encoder-Only (BERT, RoBERTa)**
- Bi-directional attention (sees whole sentence)
- Best for: Classification, NER, QA
- Can't generate new text

**Decoder-Only (GPT, Llama)**
- Causal attention (left-to-right only)
- Best for: Text generation, chatbots
- Can't efficiently classify

**Encoder-Decoder (T5, BART, PEGASUS)**
- Encoder reads input, Decoder generates output
- Best for: Translation, summarization, paraphrasing
- Transforms one text into another

### 2. Why Seq2Seq for Summarization?

**Encoder:** Reads full article with bi-directional attention
- Understands all context
- Builds rich representation

**Decoder:** Generates summary autoregressively
- Creates new text word-by-word
- Attends to encoder (what's important?)
- Maintains coherence (attends to previous summary words)

**Result:** Best of both worlds - understanding + generation

### 3. Generation Parameters

**Beam Search:**
- Keeps track of N best sequences instead of just 1
- `num_beams=1`: Greedy (fast, lower quality)
- `num_beams=4`: Balanced (recommended)
- `num_beams=8`: Diminishing returns (slow)

**Length Control:**
- `max_length=150`: Prevent rambling
- `min_length=50`: Prevent truncation
- `length_penalty=2.0`: Encourage completeness

**Temperature:**
- 0.3: Deterministic, factual (use for financial/legal)
- 0.7: Balanced (default)
- 1.5: Creative (risks hallucination)

### 4. ROUGE Evaluation

**ROUGE-1:** Unigram overlap (individual words)
**ROUGE-2:** Bigram overlap (2-word phrases)
**ROUGE-L:** Longest common subsequence (word order)

**Interpretation:**
- 0.20-0.30: Decent
- 0.30-0.40: Good
- 0.40+: Excellent

**Limitation:** Only measures n-gram overlap, not semantic meaning

---

## What to Expect

### Expected Results (CNN/DailyMail)

| Model | ROUGE-2 | Speed (per article) | Model Size | Quality |
|-------|---------|---------------------|------------|---------|
| T5-small | ~0.18-0.22 | ~2s | ~250MB | Decent baseline |
| BART-large-cnn | ~0.21-0.25 | ~6s | ~1.6GB | Better coherence |
| PEGASUS-cnn | ~0.23-0.27 | ~8s | ~2.2GB | Best quality |

**Why This Pattern?**
- T5: Fast, lightweight, good for prototyping
- BART: Trained on CNN/DailyMail, domain-adapted
- PEGASUS: Specifically designed for summarization (gap sentence generation pre-training)

### Generation Quality: Greedy vs Beam Search

**Article:** "Scientists discover new species of deep-sea fish with bioluminescent capabilities..."

**Greedy (num_beams=1):**
"Scientists find new fish. It glows. Lives deep in ocean."
- Choppy, incomplete
- May cut off mid-sentence

**Beam Search (num_beams=4):**
"Scientists have discovered a new species of deep-sea fish with bioluminescent capabilities, found at depths exceeding 2000 meters in the Pacific Ocean."
- Complete sentences
- Better flow
- More informative

---

## Common Issues and Troubleshooting

### Issue: Out of memory

**Cause:** Models too large for available RAM  
**Solution:**
- Use T5-small only (skip BART/PEGASUS)
- Reduce `max_length` from 512 to 256
- Process 1 article at a time instead of batch
- Close other applications

### Issue: First run very slow

**Cause:** Downloading models (~3-4GB) + dataset (~1.5GB)  
**Solution:**
- Wait 5-10 minutes on first run
- Models cached in `~/.cache/huggingface/`
- Dataset cached in `~/.cache/huggingface/datasets/`
- Subsequent runs instant

### Issue: T5 output is garbage

**Cause:** Forgot "summarize: " prefix  
**Solution:**
```python
# T5 requires task prefix
input_text = "summarize: " + article  # MUST include this!
```

### Issue: Summary too short/truncated

**Cause:** Default settings cut off early  
**Solution:**
```python
outputs = model.generate(
    inputs['input_ids'],
    min_length=50,        # Minimum 50 tokens
    length_penalty=2.0    # Encourage longer sequences
)
```

### Issue: Repetitive output

**Cause:** Model getting stuck in loops  
**Solution:**
```python
outputs = model.generate(
    inputs['input_ids'],
    no_repeat_ngram_size=3,  # Prevent 3-gram repetition
    repetition_penalty=1.2   # Penalize repeated tokens
)
```

---

## Lab Workflow

```
1. Setup
   - Load CNN/DailyMail dataset
   - Select 10 test articles
   ↓
2. Baseline (T5 + Greedy)
   - Load T5-small model
   - Generate with default settings
   - Observe choppy output
   ↓
3. Improved (T5 + Beam Search)
   - Add num_beams=4
   - Add length penalties
   - Compare to greedy
   ↓
4. Model Comparison
   - Load BART, PEGASUS
   - Run all 3 on same articles
   - Compare quality + speed
   ↓
5. Evaluation
   - Compute ROUGE scores
   - Human judgment
   - Speed benchmarking
   ↓
6. Parameter Experiments
   - Vary beam width (1, 2, 4, 8)
   - Vary temperature (0.3, 0.7, 1.5)
   - Analyze effects
```

---

## Real-World Applications

### Use T5-small When:
- ✅ Prototyping/MVP
- ✅ Speed critical (real-time)
- ✅ CPU-only infrastructure
- ✅ Good-enough quality acceptable

### Use BART When:
- ✅ News/article summarization
- ✅ GPU available
- ✅ Need better coherence
- ✅ Domain-specific (CNN/DailyMail training)

### Use PEGASUS When:
- ✅ Quality paramount
- ✅ Offline batch processing
- ✅ Customer-facing summaries
- ✅ Can afford 4x slower inference

### Real-World Examples:
- **News monitoring:** Summarize 1000s of articles daily
- **Customer support:** Summarize ticket conversations
- **Research:** Abstract generation for papers
- **Legal:** Summarize case documents
- **Medical:** Clinical note summarization

---

## Experiments to Try

### 1. Parameter Sensitivity Analysis
- Test beam widths: 1, 2, 4, 8, 16
- Plot quality vs inference time
- Find optimal beam width

### 2. Temperature Effects
- Generate 5 summaries with different temps
- Compare factuality vs fluency
- When to use low vs high temp?

### 3. Domain Transfer
- Try models on non-news text (product reviews, tweets)
- Observe quality degradation
- Why does domain matter?

### 4. Length Experiments
- Generate summaries of 50, 100, 150, 200 words
- How does length affect quality?
- Optimal summary length?

### 5. Error Analysis
- Find articles where all models fail
- What makes summarization hard?
- Common failure patterns?

---

## Key Insights

### 1. Architecture Matches Task
- Seq2Seq perfect for text transformation
- Encoder-only can't generate
- Decoder-only can't efficiently read full input

### 2. Generation is Probabilistic
- Models predict next token probability
- Sampling introduces randomness
- Temperature controls creativity vs safety

### 3. Beam Search > Greedy
- Greedy: myopic, picks single best token
- Beam search: considers multiple sequences
- Quality improvement worth computational cost

### 4. Parameters Matter Hugely
- Default settings often poor
- Must tune for task/domain
- No universal best settings

### 5. Trade-offs Everywhere
- Speed vs quality (T5 vs PEGASUS)
- Factuality vs fluency (low vs high temp)
- Determinism vs diversity (beam width)

---

## Tips for Success

- **Start with T5-small:** Fastest iteration
- **Use beam search:** Always better than greedy
- **Low temp for facts:** Financial, legal, medical
- **Read reference summaries:** Understand target style
- **Human evaluation:** ROUGE doesn't capture everything
- **Test edge cases:** Very long articles, technical text
- **Monitor inference time:** Production constraint

---

## Connection to Other Labs

| Lab | Focus | Architecture |
|-----|-------|--------------|
| Lab 3.1 | Text representations | N/A (manual features) |
| Lab 3.2 | Pipeline API | Encoder-only (BERT, RoBERTa) |
| **Lab 3.3** | **Summarization** | **Encoder-Decoder (T5, BART, PEGASUS)** |
| Lab 3.4 | Model comparison | All architectures |

**Progression:** Representations → Classification → Transformation → Comparison

---

## Additional Resources

### Essential:
- [CNN/DailyMail Dataset](https://huggingface.co/datasets/cnn_dailymail)
- [T5 Paper](https://arxiv.org/abs/1910.10683)
- [BART Paper](https://arxiv.org/abs/1910.13461)
- [PEGASUS Paper](https://arxiv.org/abs/1912.08777)

### Deep Dives:
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Generation Strategies](https://huggingface.co/docs/transformers/generation_strategies)

### Videos:
- [How Transformers Work](https://www.youtube.com/watch?v=4Bdc55j80l8)
- [Beam Search Explained](https://www.youtube.com/watch?v=RLWuzLLSIgw)

---

Good luck exploring Seq2Seq Transformers! Remember: generation quality depends heavily on parameters - experiment freely! 🚀
