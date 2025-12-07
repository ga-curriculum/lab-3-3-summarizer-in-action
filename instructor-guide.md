# **Module Name: Transformers Tour - Summarization Deep Dive**

**Module Time:** 120 minutes (60 min theory + 60 min lab)

---

**What This Module is About:**  
This module demystifies Transformer architectures by showing students the three families (Encoder, Decoder, Seq2Seq) and their ideal use cases. The lab focuses deeply on **Seq2Seq summarization** using real news articles, exploring generation parameters (beam search, length penalties) and comparing different models (T5, BART, PEGASUS).

**Core Objectives:**  
- Understand autoregressive text generation as probabilistic language modeling
- Differentiate three Transformer families by attention mechanisms
- Match architecture to task (Encoder=classify, Decoder=generate, Seq2Seq=transform)
- Apply Seq2Seq models to real summarization tasks
- Control generation quality through beam search and length parameters

**Must-Hit Topics:**  
- Probabilistic shift: $P(w_t | w_{t-1}, w_{t-2}, ...)$
- Self-attention mechanism vs RNN bottleneck
- Three families: Encoder-only (BERT), Decoder-only (GPT), Encoder-Decoder (T5, BART)
- Task-architecture matching framework
- Summarization with T5/BART on real articles
- Generation parameters: beam search, length penalties, temperature
- Quality comparison: greedy vs beam search

---

## 1. **The Probabilistic Shift & Attention Mechanism**
**(Time: ~30 minutes)**

-   **Purpose:** Show students that LLMs are fundamentally probability engines, not "intelligent" systems, and explain how attention solved the RNN bottleneck.

-   **Talking Points:**
    
    -   **Language Modeling as Probability:**
        -   **Core concept:** LLM predicts next word probability: $P(w_t | w_{t-1}, w_{t-2}, ..., w_1)$
        -   **Not magic:** Model doesn't "understand" - it knows statistical patterns from training data
        -   **Example:** Given "The capital of France is", model assigns:
            -   `P("Paris") = 0.85`
            -   `P("London") = 0.03`
            -   `P("Berlin") = 0.02`
        -   **Generation:** Repeatedly sample from this distribution to create text
        -   **Temperature:** Controls randomness (low=deterministic, high=creative)
    
    -   **The RNN Bottleneck (Recap):**
        -   **Problem:** RNNs compress entire document into single fixed-size vector
        -   **Sequential processing:** Must read word-by-word, left-to-right
        -   **Memory decay:** "Forgets" beginning of long inputs
        -   **Example:** Translating long legal document - RNN loses early context by page 5
        -   **Why it failed:** Single hidden state can't hold nuanced information from 1000+ tokens
    
    -   **The Breakthrough: "Attention is All You Need" (2017):**
        
        **Self-Attention Mechanism:**
        -   **Revolutionary idea:** Every token can look at ("attend to") every other token simultaneously
        -   **No sequential processing:** All tokens processed in parallel
        -   **Dynamic context:** Each token's representation influenced by all others
        
        **Example: Pronoun Resolution**
        ```
        "The animal didn't cross the street because IT was too tired"
        
        Without attention (RNN):
        - "IT" representation fixed, might reference "street" (closer)
        
        With attention:
        - "IT" looks at all words
        - High attention weight to "animal" (subject, makes sense)
        - Low attention weight to "street" (doesn't get tired)
        - Result: "IT" representation heavily weighted toward "animal"
        ```
        
        **Attention Weights Visualization:**
        ```
        Query: "IT"
        Keys:   ["The", "animal", "didn't", "cross", "the", "street", "because", "IT", "was", "too", "tired"]
        Weights: [0.01,  0.65,    0.02,    0.03,   0.01,  0.15,     0.02,     0.05, 0.02, 0.01,  0.03]
                        ^^^^                              ^^^^
                      "animal" = 0.65              "street" = 0.15
        
        Model correctly focuses on "animal"!
        ```
    
    -   **Why Attention Works:**
        -   **Parallel processing:** 1000x faster than RNNs on GPUs
        -   **Long-range dependencies:** Can relate word 1 to word 1000 directly
        -   **Interpretable:** Can visualize which words model considers important
        -   **Scalable:** More compute = better performance (scaling laws)

-   **Teaching Tips:**
    -   **Analogy:** "RNN = reading book with 5-second memory. Transformer = reading with ability to flip back to any page instantly."
    -   **Visual:** Draw attention matrix on board (tokens × tokens grid)
    -   **Interactive:** "Given 'The dog chased the cat because it was', what should 'it' attend to?"
    -   **Common misconception:** "Attention = understanding" → No! It's learned statistical pattern matching
    -   **Preview lab:** "We'll use attention-based models to summarize real articles"

---

## 2. **The Three Transformer Families**
**(Time: ~20 minutes)**

-   **Purpose:** Show that different attention configurations create specialized architectures for different tasks.

-   **Talking Points:**
    
    -   **Not All Transformers Are Equal:**
        -   Same underlying mechanism (self-attention)
        -   Different attention "wiring" = different capabilities
        -   **Key distinction:** Which tokens can attend to which?
    
    -   **The Three Families:**
        
        **Family 1: Encoder-Only (BERT, RoBERTa, DistilBERT)**
        -   **Attention type:** Bi-directional (can see whole sentence)
        -   **How it works:**
            -   Reads entire input at once
            -   Each token attends to ALL tokens (left + right context)
            -   Builds rich contextual representations
        -   **Output:** Fixed-size vector per token or per sentence
        -   **Ideal tasks:**
            -   Classification (sentiment, topic)
            -   Named Entity Recognition (NER)
            -   Question Answering (extractive)
            -   Any task requiring understanding of full context
        -   **Example:** BERT for sentiment analysis
            ```
            Input: "The movie was not good"
            - "not" attends to both "movie" and "good"
            - Understands negation context
            - Outputs: NEGATIVE (correct!)
            ```
        -   **Why not generation?** Can see future words → cheating in autoregressive task
        
        **Family 2: Decoder-Only (GPT-3/4, Llama, Bloom)**
        -   **Attention type:** Uni-directional / Causal (can only see past)
        -   **How it works:**
            -   Reads left-to-right, one token at a time
            -   Token N can only attend to tokens 1 through N-1
            -   "Causal mask" prevents seeing future
        -   **Output:** Probability distribution over next token
        -   **Ideal tasks:**
            -   Text generation (stories, code, emails)
            -   Chatbots (conversational AI)
            -   Code completion
            -   Any task requiring open-ended creation
        -   **Example:** GPT generating text
            ```
            Prompt: "The best way to learn Python is"
            Step 1: Model sees "The best way to learn Python is"
            Step 2: Predicts next token: "to" (P=0.4), "by" (P=0.3), "through" (P=0.2)
            Step 3: Sample "to", now input is "...is to"
            Step 4: Predict next token: "practice" (P=0.5), "code" (P=0.3)
            ...continues until stopping condition
            ```
        -   **Why not classification?** Only sees left context → misses right half of sentence
        
        **Family 3: Encoder-Decoder / Seq2Seq (T5, BART, PEGASUS, MarianMT)**
        -   **Attention type:** Bi-directional encoder + Causal decoder
        -   **How it works:**
            -   **Encoder:** Reads full input with bi-directional attention
            -   **Decoder:** Generates output autoregressively
            -   **Cross-attention:** Decoder attends to encoder's representations
        -   **Output:** New sequence of tokens (not just classification/next-token)
        -   **Ideal tasks:**
            -   Translation (English → French)
            -   Summarization (long article → short summary)
            -   Paraphrasing (formal → casual)
            -   Any task transforming input to semantically similar output
        -   **Example:** T5 summarizing article
            ```
            Encoder: Reads full 1000-word article
                    - Bi-directional attention
                    - Creates rich representation
            
            Decoder: Generates summary word-by-word
                    - Attends to encoder (what's important?)
                    - Attends to previous summary words (coherence)
                    - Outputs: "The article discusses climate change impacts..."
            ```
        -   **Why use both?** Encoder understands, decoder creates → best of both worlds
    
    -   **Comparison Table:**
        
        | Architecture | Attention | Input → Output | Famous Models | Best For |
        |--------------|-----------|----------------|---------------|----------|
        | **Encoder-Only** | Bi-directional | Text → Labels/Embeddings | BERT, RoBERTa, DistilBERT | Classification, NER, QA |
        | **Decoder-Only** | Causal (left-to-right) | Prompt → New Text | GPT-3/4, Llama, Bloom | Generation, Chat, Code |
        | **Encoder-Decoder** | Bi-directional + Causal | Text → Different Text | T5, BART, PEGASUS | Translation, Summarization |
    
    -   **Decision Framework:**
        
        **Ask yourself:**
        1. **Do I need to assign a label to existing text?** → **Encoder**
            - Examples: Sentiment analysis, topic classification, NER
            - Model needs full context to make judgment
        
        2. **Do I need to create completely new text from a prompt?** → **Decoder**
            - Examples: Story writing, chatbot, code completion
            - Open-ended generation, no fixed output structure
        
        3. **Do I need to transform one text into another (similar meaning, different form)?** → **Seq2Seq**
            - Examples: Translation, summarization, paraphrasing
            - Input constrains output (semantic overlap)
            - Structured transformation (article → summary)

-   **Teaching Tips:**
    -   **Analogy:** "Encoder = student reading textbook. Decoder = student writing essay. Seq2Seq = translator reading French, writing English."
    -   **Visual:** Draw three attention pattern diagrams on board
    -   **Interactive:** "I want to classify emails as spam/not spam. Which architecture?" (Encoder!)
    -   **Common mistake:** "Why not use GPT for sentiment?" → Can't see full sentence efficiently
    -   **Connect to previous labs:** "Lab 3.2 used Encoders (BERT, RoBERTa). Today: Seq2Seq!"

---

## 3. **Lab: Transformers Tour - Deep Dive into Summarization**
**(Time: ~60 minutes, 10 min intro + 50 min hands-on)**

-   **Purpose:** Students apply Seq2Seq models to real summarization task, comparing models and exploring generation parameters.

-   **Lab Overview:**
    -   **Dataset:** CNN/DailyMail news articles (real, long articles with gold summaries)
    -   **Models:** T5-small, BART, PEGASUS (compare quality and speed)
    -   **Techniques:** Beam search vs greedy, length penalties, temperature
    -   **Metrics:** ROUGE scores, human evaluation, inference time
    -   **Outcome:** Students understand how generation parameters affect quality

-   **Step-by-Step Walkthrough:**
    
    **Step 1: Load Real Dataset (5 minutes)**
    ```python
    from datasets import load_dataset
    
    # Load CNN/DailyMail dataset
    dataset = load_dataset('cnn_dailymail', '3.0.0')
    
    # Get test samples
    test_data = dataset['test'].select(range(10))  # 10 articles for comparison
    
    # Show example
    article = test_data[0]['article']
    reference_summary = test_data[0]['highlights']
    
    print(f"Article length: {len(article.split())} words")
    print(f"Reference summary: {len(reference_summary.split())} words")
    print(f"\nFirst 200 chars: {article[:200]}...")
    ```
    -   **Why CNN/DailyMail?** Industry-standard benchmark, real news articles
    -   **Article length:** Typically 500-800 words
    -   **Reference summaries:** Human-written, 3-4 sentences
    -   **Gold standard:** Can compare model output to human summary
    
    **Step 2: Baseline - T5 with Default Settings (10 minutes)**
    ```python
    from transformers import T5Tokenizer, T5ForConditionalGeneration
    
    # Load T5-small (lightweight, fast)
    tokenizer = T5Tokenizer.from_pretrained('t5-small')
    model = T5ForConditionalGeneration.from_pretrained('t5-small')
    
    # T5 requires task prefix
    input_text = "summarize: " + article
    
    # Tokenize
    inputs = tokenizer(input_text, return_tensors='pt', max_length=512, truncation=True)
    
    # Generate with DEFAULT settings (greedy decoding)
    outputs = model.generate(inputs['input_ids'])
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"T5 Summary (greedy): {summary}")
    print(f"Length: {len(summary.split())} words")
    ```
    -   **T5 specifics:** MUST prefix with "summarize: " (multi-task model)
    -   **Greedy decoding:** Default, picks single best token each step
    -   **Expected output:** Often choppy, repetitive, may cut off mid-sentence
    -   **Why default fails:** Greedy = myopic, doesn't plan ahead
    
    **Step 3: Improved - Beam Search (10 minutes)**
    ```python
    # Generate with BEAM SEARCH
    outputs_beam = model.generate(
        inputs['input_ids'],
        num_beams=4,           # Keep track of 4 best sequences
        max_length=150,        # Cap summary length
        min_length=50,         # Prevent too-short summaries
        length_penalty=2.0,    # Encourage longer, complete sentences
        early_stopping=True    # Stop when all beams finish
    )
    
    summary_beam = tokenizer.decode(outputs_beam[0], skip_special_tokens=True)
    
    print(f"\nT5 Summary (beam search): {summary_beam}")
    print(f"Length: {len(summary_beam.split())} words")
    ```
    -   **Beam search explained:**
        -   Instead of 1 best next word, keep top N sequences
        -   At each step, expand each beam by top-K tokens
        -   Prune to keep only N best overall sequences
        -   Prevents local optima (greedy trap)
    -   **Parameters:**
        -   `num_beams=4`: Sweet spot (1=greedy, 8+=diminishing returns)
        -   `max_length=150`: Prevent rambling
        -   `min_length=50`: Prevent truncation
        -   `length_penalty>1.0`: Prefer longer sequences (counteracts model's brevity bias)
    -   **Expected improvement:** More coherent, complete sentences, better flow
    
    **Step 4: Compare Models (10 minutes)**
    ```python
    from transformers import BartTokenizer, BartForConditionalGeneration
    from transformers import PegasusTokenizer, PegasusForConditionalGeneration
    import time
    
    # Load BART
    bart_tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
    bart_model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')
    
    # Load PEGASUS
    pegasus_tokenizer = PegasusTokenizer.from_pretrained('google/pegasus-cnn_dailymail')
    pegasus_model = PegasusForConditionalGeneration.from_pretrained('google/pegasus-cnn_dailymail')
    
    # Benchmark all three
    models = [
        ('T5-small', tokenizer, model),
        ('BART-large-cnn', bart_tokenizer, bart_model),
        ('PEGASUS-cnn', pegasus_tokenizer, pegasus_model)
    ]
    
    for name, tok, mdl in models:
        # Prepare input (T5 needs prefix, others don't)
        text = f"summarize: {article}" if 'T5' in name else article
        inputs = tok(text, return_tensors='pt', max_length=1024, truncation=True)
        
        # Time generation
        start = time.time()
        outputs = mdl.generate(
            inputs['input_ids'],
            num_beams=4,
            max_length=150,
            min_length=50,
            length_penalty=2.0
        )
        elapsed = time.time() - start
        
        summary = tok.decode(outputs[0], skip_special_tokens=True)
        print(f"\n{name}:")
        print(f"  Summary: {summary[:200]}...")
        print(f"  Time: {elapsed:.2f}s")
    ```
    -   **Model differences:**
        -   **T5-small:** Fast, lightweight, decent quality
        -   **BART-large-cnn:** Better quality, 3x slower, CNN-specific
        -   **PEGASUS-cnn:** Best quality, trained specifically for summarization
    -   **Expected results:**
        -   T5: ~2s per article, readable but basic
        -   BART: ~6s per article, better coherence
        -   PEGASUS: ~8s per article, best summary quality
    
    **Step 5: Evaluate with ROUGE (10 minutes)**
    ```python
    from datasets import load_metric
    
    rouge = load_metric('rouge')
    
    # Compute ROUGE scores
    predictions = [summary_t5, summary_bart, summary_pegasus]
    references = [[reference_summary]] * 3  # Need list of lists
    
    results = rouge.compute(
        predictions=predictions,
        references=references,
        use_stemmer=True
    )
    
    print("\nROUGE Scores:")
    print(f"ROUGE-1: {results['rouge1'].mid.fmeasure:.3f}")  # Unigram overlap
    print(f"ROUGE-2: {results['rouge2'].mid.fmeasure:.3f}")  # Bigram overlap
    print(f"ROUGE-L: {results['rougeL'].mid.fmeasure:.3f}")  # Longest common subsequence
    ```
    -   **ROUGE explained:**
        -   ROUGE-1: Unigram overlap (individual word matches)
        -   ROUGE-2: Bigram overlap (2-word phrase matches)
        -   ROUGE-L: Longest Common Subsequence (word order similarity)
        -   **Interpretation:** Higher = more overlap with reference summary
        -   **Limitation:** Doesn't measure semantic meaning, just n-gram overlap
    -   **Expected scores:** PEGASUS > BART > T5 (0.35-0.45 typical for ROUGE-2)
    
    **Step 6: Generation Parameter Experiments (15 minutes)**
    ```python
    # Experiment 1: Temperature
    # Low temp = deterministic, High temp = creative
    
    for temp in [0.3, 0.7, 1.0, 1.5]:
        outputs = model.generate(
            inputs['input_ids'],
            max_length=150,
            do_sample=True,         # Enable sampling (vs argmax)
            temperature=temp,
            top_p=0.9              # Nucleus sampling
        )
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nTemp={temp}: {summary[:150]}...")
    
    # Experiment 2: Beam width
    for beams in [1, 2, 4, 8]:
        outputs = model.generate(
            inputs['input_ids'],
            num_beams=beams,
            max_length=150
        )
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nBeams={beams}: {summary[:150]}...")
    ```
    -   **Temperature effects:**
        -   0.3: Safe, predictable, may be boring
        -   0.7: Balanced (recommended)
        -   1.0: More creative, slight risk of incoherence
        -   1.5: Very creative, higher hallucination risk
    -   **Beam search effects:**
        -   1 beam: Greedy, fast, lower quality
        -   2-4 beams: Good balance
        -   8+ beams: Diminishing returns, much slower
    -   **For summarization:** Low temperature (factual), 4-5 beams (quality)

-   **Common Issues:**
    -   **"Model output truncated?"** → Increase `max_length` parameter
    -   **"Summary too short?"** → Increase `min_length` or `length_penalty`
    -   **"Repetitive text?"** → Lower `repetition_penalty` or use `no_repeat_ngram_size=3`
    -   **"Out of memory?"** → Use smaller model (T5-small vs T5-base) or reduce `max_length`
    -   **"Slow generation?"** → Reduce `num_beams`, use smaller model, or batch process

-   **Teaching Tips:**
    -   **Side-by-side comparison:** Show greedy vs beam search on same article
    -   **Live parameter tuning:** Change beam width, watch quality change in real-time
    -   **Discuss trade-offs:** "PEGASUS best but 4x slower - worth it?"
    -   **Connect to theory:** "Beam search = searching tree of possible sequences"
    -   **Real-world application:** "Summarizing customer support tickets, news monitoring, research paper abstracts"

---

## 4. **Wrap-Up and Reflection**
**(Time: ~10 minutes)**

-   **Purpose:** Consolidate learning, discuss architecture-task matching, preview future topics.

-   **Reflection Questions:**
    
    1. **"Why can't a Decoder-only model (GPT) easily perform classification as efficiently as BERT?"**
        -   Answer: Decoder = causal attention (left-to-right only)
        -   For classification, need full sentence context
        -   GPT must generate token-by-token, can't see right context
        -   BERT reads whole sentence at once, more efficient for classification
        -   Example: "The movie was not good" → GPT processes "not" before seeing "good"
    
    2. **"When summarizing sensitive financial documents, would you prefer higher or lower temperature?"**
        -   Answer: Lower temperature (0.3-0.5)
        -   Why? Financial summaries must be factual, accurate
        -   High temp = creative but risks hallucination/fabrication
        -   Low temp = deterministic, sticks to input facts
        -   Trade-off: May be less fluent, but more trustworthy
        -   Example: Legal documents, medical records → always low temperature
    
    3. **"T5 treats every problem as text-to-text. How does this differ from BERT's specialized heads?"**
        -   **BERT approach:** Different task = different output head
            -   Classification → Linear layer + softmax
            -   NER → Token-level classifier
            -   QA → Span prediction layer
            -   Must train separate head for each task
        -   **T5 approach:** Unified text-to-text framework
            -   Classification → Generate label as text: "positive" or "negative"
            -   NER → Generate entities as text: "Apple: ORG, Tim Cook: PER"
            -   QA → Generate answer as text: "Paris is the capital"
            -   Single decoder handles all tasks
        -   **Trade-offs:**
            -   T5: More flexible, easier to add tasks, but slower inference
            -   BERT: Faster for specific task, but less flexible
        -   **Why T5 works:** Pre-trained on diverse text-to-text tasks (transfer learning)

-   **Key Takeaways:**
    
    -   **Architecture matters:** Match attention type to task requirements
    -   **Seq2Seq for transformation:** When input and output both text but different
    -   **Generation is probabilistic:** Control randomness with temperature, diversity with beams
    -   **Parameter tuning crucial:** Default settings often suboptimal
    -   **Quality vs speed trade-off:** PEGASUS best but slowest, T5 fast but decent
    -   **Always evaluate:** ROUGE scores + human judgment
    -   **Real-world constraints:** Latency, cost, quality requirements vary

-   **Next Steps:**
    -   Lab 3.4 will compare models systematically (BERT vs DistilBERT benchmarking)
    -   Unit 4: Building and fine-tuning custom models
    -   Advanced topic: Bias and fairness in generation (covered in Lab 3.4)

---

## **Additional Instructor Notes**

### Pre-Lab Checklist:

Students should:
- [ ] Have completed Labs 3.1-3.2 (representations + pipelines)
- [ ] Install: `transformers`, `torch`, `datasets`, `rouge-score`
- [ ] Stable internet (models download: T5-small ~250MB, BART-large ~1.6GB, PEGASUS ~2.2GB)
- [ ] 10GB free disk space (for models + CNN/DailyMail dataset ~1.5GB)
- [ ] GPU recommended but not required (CPU works, 3-5x slower)

### Important Reminders:

- **T5 task prefix:** Students MUST add "summarize: " prefix for T5, easy to forget
- **First run slow:** Model + dataset downloads take 5-10 minutes, cached after
- **GPU vs CPU:** GPU 5-10x faster, but CPU acceptable for lab
- **Quality expectations:** Model summaries won't match human quality, that's OK
- **ROUGE interpretation:** 0.30-0.45 is good for ROUGE-2, students may expect higher

### Demo Ideas:

1. **Live parameter tuning:** Change beam width 1→4→8, show quality improvement plateau
2. **Temperature effects:** Generate multiple summaries with different temps, vote on best
3. **Model comparison:** Show same article through all 3 models side-by-side
4. **Failure cases:** Show when models hallucinate or miss key facts

### Extension Topics:

- Abstractive vs extractive summarization
- Multi-document summarization
- Fine-tuning on domain-specific data
- Controlling summary style (formal/casual)
- Factual consistency checking

### Troubleshooting:

| Problem | Solution |
|---------|----------|
| Out of memory | Use T5-small only, reduce batch size, reduce max_length |
| Model download fails | Check internet, try different mirror, download manually |
| Repetitive output | Add `repetition_penalty=1.2`, `no_repeat_ngram_size=3` |
| Truncated summary | Increase `max_length`, adjust `length_penalty` |
| Too slow on CPU | Use T5-small, reduce num_beams, process fewer articles |

---

## **Session Resources**

### Essential:
- [CNN/DailyMail Dataset](https://huggingface.co/datasets/cnn_dailymail)
- [T5 Paper](https://arxiv.org/abs/1910.10683)
- [BART Paper](https://arxiv.org/abs/1910.13461)
- [PEGASUS Paper](https://arxiv.org/abs/1912.08777)

### Deep Dives:
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Hugging Face Generation Guide](https://huggingface.co/docs/transformers/main_classes/text_generation)

### Videos:
- [How Transformers Work](https://www.youtube.com/watch?v=4Bdc55j80l8)
- [Beam Search Explained](https://www.youtube.com/watch?v=RLWuzLLSIgw)

This comprehensive session bridges Transformer theory with hands-on summarization practice, preparing students for advanced NLP engineering and model selection decisions.
