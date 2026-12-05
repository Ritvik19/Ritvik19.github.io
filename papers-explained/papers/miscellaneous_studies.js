const miscellaneous_studies = [
  {
    title: "ULMFiT",
    link: "acc076afe367",
    date: "Jan 2018",
    description:
      "A transfer learning method for NLP that enables CV-like transfer learning for any NLP task. It uses techniques like discriminative fine-tuning, slanted triangular learning rates, and gradual unfreezing to retain previous knowledge and avoid catastrophic forgetting during fine-tuning.",
    tags: ["Transfer Learning", "Language Models"],
  },
  {
    title: "TLDR",
    link: "a31d787cd365",
    date: "April 2020",
    description:
      "Extreme summarization for scientific papers, creating concise, single-sentence summaries of key contributions.",
    tags: [],
  },
  {
    title: "KL Divergence VS MSE for Knowledge Distillation",
    link: "97988e80de3e",
    date: "May 2021",
    description:
      "Theoretically and empirically demonstrates that MSE loss outperforms the traditional KL divergence loss in knowledge distillation by focusing on logit matching, and further shows that sequential distillation enhances performance and that using KL divergence loss with a small tau can mitigate label noise.",
    tags: [],
  },
  {
    title: "Sparse Upcycling",
    link: "804de5de9c18",
    date: "December 2022",
    description:
      "A method for upgrading pretrained dense neural network models into larger, sparsely activated Mixture-of-Experts models by initializing them from a dense checkpoint and continuing training with a relatively small additional computational budget.",
    tags: ["Language Models", "Mixture-of-Experts"]
  },
  {
    title: "Text Classification with Gzip",
    link: "ffda2859c6f4",
    date: "December 2022",
    description:
      "A simple, lightweight, and universal non-parametric method for text classification that combines a lossless compressor (like gzip) with a k-nearest-neighbor classifier.",
    tags: ["Text Classification"],
  },
  {
    title: "Are Emergent Abilities of Large Language Models a Mirage?",
    link: "4160cf0e44cb",
    date: "April 2023",
    description:
      "Presents an alternative explanation for emergent abilities, i.e. emergent abilities are created by the researcher’s choice of metrics, not fundamental changes in model family behaviour on specific tasks with scale.",
    tags: [],
  },
  {
    title: "Scaling Data-Constrained Language Models",
    link: "2a4c18bcc7d3",
    date: "May 2023",
    description:
      "This study investigates scaling language models in data-constrained regimes.",
    tags: [],
  },
  {
    title: "Multiagent Debate",
    link: "1a1693d5fa5e",
    date: "May 2023",
    description:
      "Involves multiple language model instances independently generating answers to a query, then iteratively critiquing and updating their responses based on others' answers over multiple rounds, ultimately converging on a single, refined answer. This process mimics multi-threaded reasoning and multi-source fact-checking, leveraging the collective intelligence of the models to improve factual accuracy and reasoning capabilities.",
    tags: ["Agentic Systems"],
  },
  {
    title: "GGUF",
    link: "bd7ec5b06f54",
    date: "August 2023",
    description:
      "A binary file format designed for storing and loading large language models (LLMs), specifically for inference, primarily within the GGML ecosystem and its derivatives like llama.cpp.",
    tags: ["File Formats"],
  },
  {
    title: "RAGAS",
    link: "4594fc4d96b9",
    date: "September 2023",
    description:
      "A framework for reference-free evaluation of RAG systems, assessing the retrieval system's ability to find relevant context, the LLM's faithfulness in using that context, and the overall quality of the generated response.",
    tags: ["LLM Evaluation"],
  },
  {
    title: "ConvNets Match Vision Transformers at Scale",
    link: "496690f604c7",
    date: "October 2023",
    description:
      "Challenges the belief that Vision Transformers outperform ConvNets on large datasets by demonstrating that ConvNets, specifically NFNets, achieve comparable performance when pre-trained on a large dataset and fine-tuned on ImageNet.",
    tags: ["Vision Transformers", "Convolutional Neural Networks"],
  },
  {
    title: "DSPy",
    link: "fe8af7e35091",
    date: "October 2023",
    description:
      "A programming model that abstracts LM pipelines as text transformation graphs, i.e. imperative computation graphs where LMs are invoked through declarative modules, optimizing their use through a structured framework of signatures, modules, and teleprompters to automate and enhance text transformation tasks.",
    tags: ["Prompt Optimization"],
  },
  {
    title: "LLMLingua",
    link: "f9b2f53f5f9b",
    date: "October 2023",
    description:
      "A novel coarse-to-fine prompt compression method, incorporating a budget controller, an iterative token-level compression algorithm, and distribution alignment, achieving up to 20x compression with minimal performance loss.",
    tags: ["Prompt Compression"],
  },
  {
    title: "LongLLMLingua",
    link: "45961fa703dd",
    date: "October 2023",
    description:
      "A novel approach for prompt compression to enhance performance in long context scenarios using question-aware compression and document reordering.",
    tags: ["Prompt Compression"],
  },
  {
    title: "An In-depth Look at Gemini's Language Abilities",
    link: "540ca9046d8e",
    date: "December 2023",
    description:
      "A third-party, objective comparison of the abilities of the OpenAI GPT and Google Gemini models with reproducible code and fully transparent results.",
    tags: [],
  },
  {
    title: "STORM",
    link: "2c55270d3150",
    date: "February 2024",
    description:
      "A writing system that addresses the prewriting stage of long-form article generation by researching diverse perspectives, simulating multi-perspective question-asking, and curating information to create an outline, ultimately leading to more organized and comprehensive articles compared to baseline methods.",
    tags: ["Agentic Systems"],
  },
  {
    title: "NuNER",
    link: "03e092dfb6ff",
    date: "February 2024",
    description:
      "A foundation model for Named Entity Recognition (NER) created by further pre-training RoBERTa, using contrastive training on a large dataset annotated by GPT-3.5, derived from a subset of C4.",
    tags: ["Language Models", "Named Entity Recognition", "Synthetic Data"],
  },
  {
    title: "LLMLingua2",
    link: "510c752368a8",
    date: "March 2024",
    description:
      "A novel approach to task-agnostic prompt compression, aiming to enhance generalizability, using  data distillation and leveraging a Transformer encoder for token classification.",
    tags: ["Prompt Compression"],
  },
  {
    title: "MiniCheck",
    link: "08d4d5cb9c57",
    date: "April 2024",
    description:
      "A fact-checking system designed to verify statements generated by LLMs against grounding documents. It leverages synthetically generated training data to teach a smaller model to effectively check multiple facts within a sentence against multiple sentences in the grounding documents, achieving performance comparable to GPT-4 with significantly lower cost and faster inference speed.",
    tags: ["Language Models", "LLM Evaluation", "Fact-Checking"],
  },
  {
    title: "gzip Predicts Data-dependent Scaling Laws",
    link: "44c1d94b1213",
    date: "May 2024",
    description:
      "Demonstrates that scaling laws are sensitive to differences in data complexity and gzip compression algorithm, is an effective predictor of how data complexity impacts scaling properties.",
    tags: ["Scaling Laws", "Data Complexity"],
  },
  {
    title: "PromptWizard",
    link: "228568783085",
    date: "May 2024",
    description:
      "A  framework that leverages LLMs to iteratively synthesize and refine prompts tailored to specific tasks by optimizing both prompt instructions and in-context examples, maximizing model performance.",
    tags: ["Prompt Optimization"],
  },
  {
    title: "LearnLM Tutor",
    link: "77503db05415",
    date: "May 2024",
    description:
      "A text-based gen AI tutor based on Gemini 1.0, further fine- tuned for 1:1 conversational tutoring with improved education-related capabilities over a prompt tuned Gemini 1.0.",
    tags: ["Language Models", "Gemini"],
  },
  {
    title: "Monte Carlo Tree Self-refine",
    link: "79bffb070c1a",
    date: "June 2024",
    description:
      "Integrates LLMs with Monte Carlo Tree Search to enhance performance in complex mathematical reasoning tasks, leveraging systematic exploration and heuristic self-refine mechanisms to improve decision-making frameworks.",
    tags: ["Scientific Data"],
  },
  {
    title: "NuExtract",
    link: "f722082999b5",
    date: "June 2024",
    description:
      "Small language models fine-tuned on a synthetic dataset of C4 text passages and LLM-generated structured extraction templates and outputs, achieving comparable or superior performance to much larger LLMs like GPT-4 on complex extraction tasks while being significantly smaller and offering zero-shot, hybrid few-shot (using output examples), and fine-tuning capabilities.",
    tags: ["Language Models", "Named Entity Recognition", "Synthetic Data"],
  },
  {
    title: "Proofread",
    link: "4e1fe4eccf01",
    date: "June 2024",
    description:
      "A Gboard feature powered by a server-side LLM, enabling seamless sentence-level and paragraph-level corrections with a single tap.",
    tags: ["Language Models"],
  },
  {
    title: "Gemma APS",
    link: "8fac1838b9ef",
    date: "June 2024",
    description:
      "Proposes a scalable, yet accurate, proposition segmentation model by modeling Proposition segmentation as a supervised task by training LLMs on existing annotated datasets.",
    tags: ["Language Models", "Gemma"],
  },
  {
    title: "Shield Gemma",
    link: "d779fd66ee3e",
    date: "July 2024",
    description:
      "A comprehensive suite of LLM-based safety content moderation models ranging from 2B to 27B parameters built upon Gemma2 that provide predictions of safety risks across key harm types (sexually explicit, dangerous content, harassment, hate speech) in both user input and LLM-generated output.",
    tags: ["Language Models", "Gemma", "LLM Safety"],
  },
  {
    title: "OmniParser",
    link: "2e895f6f2c15",
    date: "August 2024",
    description:
      "A method for parsing user interface screenshots into structured elements, enhancing the ability of GPT-4V to generate actions grounded in the interface by accurately identifying interactable icons and understanding element semantics.",
    tags: ["Language Models", "Multimodal Models", "BLIP"],
  },
  {
    title: "Reader-LM",
    link: "7382b9eb6ed9",
    date: "September 2024",
    description:
      "Small multilingual models specifically trained to generate clean markdown directly from noisy raw HTML, with a context length of up to 256K tokens.",
    tags: ["Language Models"],
  },
  {
    title: "DataGemma",
    link: "cf0d2f40d867",
    date: "September 2024",
    description:
      "A set of models that aims to reduce hallucinations in LLMs by grounding them in the factual data of Google's Data Commons, allowing users to ask questions in natural language and receive responses based on verified information from trusted sources.",
    tags: ["Language Models", "Transformer Decoder", "Small LLMs", "Gemma"],
  },
  {
    title: "GSM-Symbolic",
    link: "759d379052c7",
    date: "October 2024",
    description:
      "Investigates the true mathematical reasoning capabilities of LLMs by introducing GSM-Symbolic, a new benchmark based on symbolic templates, revealing that LLMs exhibit inconsistent performance, struggle with complex questions, and appear to rely on pattern recognition rather than genuine logical reasoning.",
    tags: ["Scientific Data"],
  },
  {
    title: "NuExtract 1.5",
    link: "f722082999b5#83ce",
    date: "October 2024",
    description:
      "An upgrade of NuExtract trained on a multilingual synthetic dataset derived from C4 documents and LLM-generated structured extraction templates and outputs, incorporating longer documents and a 'continuation' training methodology for handling documents exceeding typical context windows, resulting in a model capable of multilingual, long-document structured extraction with performance comparable or superior to much larger LLMs.",
    tags: ["Language Models", "Named Entity Recognition", "Synthetic Data"],
  },
  {
    title: "LearnLM",
    link: "df8cdc2fed45",
    date: "December 2024",
    description:
      "Combines Supervised Fine-Tuning (SFT) with Reinforcement Learning from Human Feedback (RLHF) to enhance pedagogical instruction in conversational AI, co-trained with Gemini's SFT, Reward Model (RM), and RL stages.",
    tags: ["Language Models", "Gemini"],
  },
  {
    title: "Open Scholar",
    link: "76b1b2df7b99",
    date: "December 2024",
    description:
      "A retrieval-augmented large language model specializing in scientific literature synthesis. It uses a large datastore of 45 million open-access papers, specialized retrievers, an open-source 8B model trained on synthetically generated data and iterative self-feedback generation to answer scientific queries with accurate citations.",
    tags: ["Scientific Data", "Agentic Systems"],
  },
  {
    title: "Shiksha",
    link: "ad09f6db7f38",
    date: "December 2024",
    description:
      "Addresses the challenge of training machine translation models to effectively handle scientific and technical language, particularly for low-resource Indian languages, by creating a multilingual parallel corpus containing over 2.8 million translation pairs across eight Indian languages by mining human-translated transcriptions of NPTEL video lectures.",
    tags: ["Language Models", "Multilingual Models"],
  },
  {
    title: "Multi-LLM Text Summarization",
    link: "6141d1276772",
    date: "December 2024",
    description:
      "Introduces a novel multi-LLM summarization framework with centralized and decentralized approaches. Multiple LLMs generate diverse summaries, and either a single LLM (centralized) or all LLMs (decentralized) evaluate them iteratively.",
    tags: ["Language Models", "Agentic Systems"],
  },
  {
    title: "Reader LM v2",
    link: "b5bed3f57fbe",
    date: "December 2024",
    description:
      "A 1.5B parameter language model specializing in converting raw HTML to markdown or JSON, handling up to 512K tokens and supporting 29 languages. Trained with a new paradigm and higher-quality data, it treats HTML-to-markdown as translation, and addresses the degeneration issues of its predecessor through contrastive loss.",
    tags: ["Language Models"],
  },
  {
    title: "OmniParser V2",
    link: "2e895f6f2c15#6ac5",
    date: "February 2025",
    description:
      "Improves upon OmniParser with higher accuracy on smaller elements, faster inference, achieved through training with larger datasets and a smaller icon caption model.",
    tags: ["Language Models", "Multimodal Models", "BLIP"],
  },
  {
    title: "Competitive Programming with Large Reasoning Models",
    link: "51836dbf584e",
    date: "February 2025",
    description:
      "Explores how reinforcement learning significantly improves large language model performance on competitive programming and software engineering tasks, comparing OpenAI models o1, o1-ioi, and o3.",
    tags: ["Language Models", "OpenAI", "GPT"],
  },
  {
    title: "olmOCR",
    link: "bc9158752901",
    date: "February 2025",
    description:
      "An open-source Python toolkit that converts PDFs into linearized plain text while preserving structured content (sections, tables, lists, equations, etc.). It uses a document-anchoring approach, leveraging a fine-tuned 7B VLM.",
    tags: ["Language Models", "Multimodal Models", "OCR"],
  },
  {
    title: "olmOCR",
    link: "291cbda5f5fe",
    date: "February 2025",
    description:
      "An open-source toolkit designed for extracting and linearizing text from PDFs into clean, plain text suitable for language model development. It utilizes a fine-tuned 7B VLM trained on a diverse dataset of 260,000 PDF pages and includes a benchmark, olmOCR-Bench, for evaluating document extraction tools.",
    tags: ["Language Models", "Multimodal Models", "OCR"],
  },
  {
    title: "Rethinking Compute-Optimal Test-Time Scaling",
    link: "732ee1134883",
    date: "February 2025",
    description:
      "Investigates compute-optimal Test-Time Scaling (TTS) for Large Language Models (LLMs), focusing on the influence of policy models, Process Reward Models (PRMs), and problem difficulty. Through experiments on MATH-500 and AIME24.",
    tags: ["Language Models"],
  },
  {
    title: "CHallenging AI with Synthetic Evaluations (CHASE)",
    link: "84857503f39c",
    date: "February 2025",
    description:
      "A framework for generating challenging LLM evaluation benchmarks synthetically, using a bottom-up approach, building complex problems from simpler components and hiding solution elements within the context, while decomposing the generation process into verifiable sub-tasks to ensure correctness.",
    tags: ["Synthetic Data", "LLM Evaluation"],
  },
  {
    title: "Large-Scale Data Selection for Instruction Tuning",
    link: "72ef9f8221aa",
    date: "March 2025",
    description:
      "Investigates the effectiveness and scalability of automated data selection methods for instruction-tuning LLMs, finding that many existing methods underperform random selection at larger scales. A variant of representation-based data selection (RDS+), using weighted mean pooling of pre-trained LM hidden states, consistently outperforms other methods, including in multi-task settings.",
    tags: [],
  },
  {
    title: "Transformers without Normalization",
    link: "a1cec27c2c4f",
    date: "March 2025",
    description:
      "Introduces Dynamic Tanh (DyT), a simple element-wise operation replacing normalization layers in Transformers, achieving comparable or better performance across various tasks in vision, language, and speech by emulating Layer Normalization's tanh-like activation mapping and scaling without statistical computation, challenging the perceived indispensability of normalization and potentially improving efficiency.",
    tags: ["Transformers"],
  },
  {
    title: "SmolDocling",
    link: "a788ac739b92",
    date: "March 2025",
    description:
      "A compact 256M parameter vision-language model designed for end-to-end document conversion into a novel universal markup format called DocTags, which captures content, structure, and spatial location of all page elements. It leverages a curriculum learning approach trained on augmented existing and novel datasets for comprehensive document understanding, achieving performance comparable to much larger models while minimizing computational requirements.",
    tags: ["Multimodal Models"],
  },
  {
    title: "MDocAgent",
    link: "db1c83ddc4ee",
    date: "March 2025",
    description:
      "A multi-modal, multi-agent framework for document understanding that leverages RAG with 5 specialized (general, critical, text, image, and summarizing) agents to improve complex question answering on documents with rich textual and visual information.",
    tags: ["Agentic Systems"],
  },
  {
    title: "QALIGN",
    link: "977600e913fb",
    date: "April 2025",
    description:
      "A test-time alignment method that uses Markov Chain Monte Carlo (MCMC) sampling to generate a sequence of increasingly aligned text samples, guided by a reward model. It then selects the final output using Minimum Bayes Risk (MBR) over the generated samples.",
    tags: ["Language Models"],
  },
  {
    title:
      "Does RL Incentivize Reasoning Capacity in LLMs Beyond the Base Model",
    link: "77ae394a5054",
    date: "April 2025",
    description:
      "Challenges the prevailing belief that RLVR significantly improves LLMs' reasoning abilities, finding instead that while RLVR increases sampling efficiency for correct answers at low k values in pass@k, it actually restricts the overall reasoning capacity boundary at high k values compared to base models due to reduced exploration of potentially successful reasoning paths already present in the base model.",
    tags: ["Language Models"],
  },
  {
    title: "The Ladder of Reasoning",
    link: "e58f9727abec",
    date: "April 2025",
    description:
      "Analyzes the impact of supervised fine-tuning (SFT) on language models' mathematical reasoning abilities using the AIME24 dataset, revealing a ladder-like structure of problem difficulty (Easy, Medium, Hard, Exh). The study finds that progressing through these tiers requires different capabilities, with R1 reasoning sufficient for Medium-level, stability in deeper exploration needed for Hard-level, and unconventional problem-solving skills required for Exh-level, while also highlighting the importance of scaling SFT datasets and the limitations of SFT alone in achieving higher-level reasoning.",
    tags: ["LLM for Math"],
  },
  {
    title: "Crosslingual Reasoning through Test-Time Scaling",
    link: "ee069fcca028",
    date: "May 2025",
    description:
      "Investigates the crosslingual generalization capabilities of English-centric Reasoning Language Models (RLMs) through test-time scaling. It demonstrates that scaling up inference compute for these models improves multilingual mathematical reasoning, reveals a quote-and-think language-mixing pattern, discovers a strategy to control reasoning language (with better performance in high-resource languages), and observes poor out-of-domain reasoning generalization.",
    tags: ["Language Models"],
  },
  {
    title: "Examining Citation Relationships using LLMs",
    link: "cfc3e9bda93f",
    date: "May 2025",
    description:
      "Addresses interpretability of LLMs in document-based tasks through attribution, which involves tracing generated outputs back to their source documents, through two techniques: a zero-shot approach framing attribution as textual entailment (using flan-ul2) and an attention-based binary classification technique (using flan-t5-small)",
    tags: ["Language Models"],
  },
  {
    title: "short-m@k",
    link: "e0b516dbb7c0",
    date: "May 2025",
    description:
      "Challenges the assumption that longer reasoning chains in LLMs lead to better reasoning, demonstrating that shorter chains are often more accurate and propose a new inference method, short-m@k, which executes parallel generations and halts after m chains, using majority voting for the final answer, achieving similar or superior performance with reduced computational costs and inference time.",
    tags: ["Language Models", "LLM for Math"],
  },
  {
    title: "AutoL2S",
    link: "9ab82981a24c",
    date: "May 2025",
    description:
      "A framework designed to enable LLMs to compress their reasoning paths based on the complexity of the question, reducing unnecessary long CoT reasoning by training on data annotated with both long and short CoT paths and a special <EASY> token to indicate when shorter reasoning suffices.",
    tags: ["Language Models"],
  },
  {
    title: "Paper2Poster",
    link: "504437bba4cc",
    date: "May 2025",
    description:
      "A multi-agent pipeline that distills papers into structured assets, plans layouts, and refines panels with visual feedback.",
    tags: ["Agentic Systems"],
  },
  {
    title: "Hallucination Tax of Reinforcement Finetuning",
    link: "17ddb7ae2620",
    date: "May 2025",
    description:
      "Identifies that models become more prone to confidently hallucinate answers to unanswerable questions. To address this, SUM (Synthetic Unanswerable Math), a dataset of unanswerable math problems, is introduced and demonstrates that incorporating a small portion of SUM during RFT significantly restores appropriate refusal behavior and improves generalization to other tasks.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "Who Reasons in LLMs?",
    link: "301725c9fce2",
    date: "May 2025",
    description:
      "Hypothesizes that the reasoning capabilities in well-trained LLMs are primarily attributed to the output projection module (o_proj) in the Transformer's multi-head self-attention module, while other modules contribute more to fluent dialogue.",
    tags: ["Language Models"],
  },
  {
    title: "Evaluation is All You Need",
    link: "648b9ede2d5e",
    date: "June 2025",
    description:
      "The study reveals that the benchmark evaluation results of reasoning models are subject to significant fluctuations caused by various factors. Subtle differences in evaluation conditions can lead to substantial variations in results, making their claimed performance improvements difficult to reproduce reliably.",
    tags: ["LLM Evaluation"],
  },
  {
    title: "Treasure Hunt",
    link: "be83ba0d6e1c",
    date: "June 2025",
    description:
      "Explores improving the performance of large language models (LLMs) on underrepresented use cases by optimizing training protocols with \"Treasure Markers.\" These markers, representing detailed data characteristics and task provenance, are used during training to improve controllability and performance, especially on long-tail examples, and can be inferred automatically at inference time, leading to significant gains in generation quality and adherence to constraints.",
    tags: ["Language Models"],
  },
  {
    title: "Claude Research",
    link: "334b1f6a353b",
    date: "June 2025",
    description:
      "A multi-agent system developed by Anthropic that allows Claude to search across the web, Google Workspace, and integrations to accomplish complex tasks. It uses a multi-agent architecture with an orchestrator-worker pattern, where a lead agent coordinates the process and delegates to specialized subagents that operate in parallel.",
    tags: ["Agentic Systems", "Anthropic", "Claude"],
  },
  {
    title: "Kimi Researcher",
    link: "baa1c9f4ae68",
    date: "June 2025",
    description:
      "An autonomous agent that excels at multi-turn search and reasoning. It performs an average of 23 reasoning steps and explores over 200 URLs per task. Built on an internal version of the Kimi k-series model and trained entirely through end-to-end agentic reinforcement learning.",
    tags: ["Agentic Systems"],
  },
  {
    title: "Universal Tokenizer",
    link: "1dfd6e76cbd1",
    date: "June 2025",
    description:
      "Explores how to improve the ability of multilingual LLMs to adapt to new languages after pretraining, focusing on tokenizer design and proposes using a universal tokenizer trained on more languages than the pretraining languages, demonstrating that this approach significantly enhances language adaptation capabilities, even for languages unseen during pretraining, with minimal performance compromise on the original pretraining languages.",
    tags: ["Language Models", "Multilingual Models"],
  },
  {
    title: "Vision-Guided Chunking",
    link: "882220193e09",
    date: "June 2025",
    description:
      "Introduces a vision-guided chunking approach that uses Large Multimodal Models to process PDF documents in batches, preserving semantic coherence and structural integrity across page boundaries. The method addresses the limitations of traditional text-based chunking in RAG systems by effectively handling complex layouts, tables, figures, and multi-page content.",
    tags: ["Multimodal Models", "Document Understanding"],
  },
  {
    title: "NuExtract 2.0",
    link: "f722082999b5#7396",
    date: "July 2025",
    description:
      "A specialized LLM for extracting structured information from both text and image documents. It introduces vision capabilities to handle scanned documents, PDFs, and images directly, abstraction for tasks like classification and reformulation, and in-context learning to customize the model with examples in the prompt.",
    tags: ["Multimodal Models", "Document Understanding"],
  },
  {
    title: "Answer Matching",
    link: "0940b4c50570",
    date: "July 2025",
    description:
      "Argues that multiple-choice benchmarks, traditionally used for evaluating language models, suffer from a critical flaw: they allow models to exploit discriminative shortcuts and answer questions without truly understanding or generating the correct response. Proposes 'Answer Matching' as a superior alternative for evaluating the generative capabilities of language models.",
    tags: ["LLM Evaluation"],
  },
  {
    title: "Reasoning or Memorization",
    link: "29b5c073ed55",
    date: "July 2025",
    description:
      "Investigates the reasoning capabilities of LLMs enhanced by RL, focusing on discrepancies in reported improvements across different model families like Qwen2.5 and Llama. It reveals that Qwen2.5's superior performance on mathematical benchmarks like MATH-500 may be due to data contamination from its pre-training on web-scale corpora, and demonstrates that only accurate reward signals consistently improve mathematical reasoning performance in RL.",
    tags: ["Language Models", "LLM for Math"],
  },
  {
    title: "Gemini 2.5 Pro Capable of Winning Gold at IMO 2025",
    link: "0e76cc8ae940",
    date: "July 2025",
    description:
      "Presents a novel methodology based on pipeline design and prompt engineering with the Gemini 2.5 Pro model, solving  5 out of the 6 problems of IMO 2025.",
    tags: ["Language Models", "Gemini", "LLM for Math", "Agentic Systems"],
  },
  {
    title: "Context Rot",
    link: "4bbd72d77631",
    date: "July 2025",
    description:
      "Extends the Needle in a Haystack benchmark to include semantic matches, variations in haystack content, conversational question-answering, and a synthetic word replication task, demonstrating that LLMs exhibit non-uniform performance, i.e. performance degrades with increasing input length, even on simple tasks.",
    tags: ["Language Models"],
  },
  {
    title: "Multi-Domain Reasoning via Reinforcement Learning",
    link: "71568a744ecd",
    date: "July 2025",
    description:
      "Investigates multi-domain reasoning in LLMs using RLVR, focusing on mathematical reasoning, code generation, and logical puzzle solving. The research evaluates in-domain improvements, cross-domain generalization, interactions during combined training, the influence of SFT on RL, and the impacts of curriculum learning, reward design, and language-specific factors, providing insights for optimizing RL methodologies to foster comprehensive, multi-domain reasoning capabilities in LLMs.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "GEPA",
    link: "fa0f055c2e43",
    date: "July 2025",
    description:
      "A reflective prompt optimizer for compound AI systems that replaces scalar-reward RL (like GRPO) with natural-language-based learning from rollouts. It serializes full system trajectories (instructions, reasoning chains, tool calls, error messages, etc.), reflects on them in language to diagnose failures and propose prompt mutations, and then uses multi-objective evolutionary search with a Pareto front to combine complementary high-level rules while avoiding local optima.",
    tags: ["Agentic Systems", "Prompt Optimization"],
  },
  {
    title: "OpenAI Harmony Response Format",
    link: "e1aed3d15afe#31fa",
    date: "August 2025",
    description:
      "A chat format that structures conversations with special tokens and roles (system, developer, user, assistant, tool) to define message types, reasoning effort, instructions, and available tools, while utilizing channels (final, analysis, commentary) to separate user-facing responses from internal reasoning and tool calls, ensuring proper model behavior and safety.",
    tags: ["OpenAI"],
  },
  {
    title: "Anatomy of a Machine Learning Ecosystem",
    link: "f95f60950eb5",
    date: "August 2025",
    description:
      "This work analyzes 1.86 million models on Hugging Face. The study of model family trees—networks that connect fine-tuned models to their base or parent—reveals sprawling fine-tuning lineages that vary widely in size and structure. Using an evolutionary biology lens to study ML models, model metadata and model cards are used to measure the genetic similarity and mutation of traits over model families.",
    tags: [],
  },
  {
    title: "Deep Think with Confidence (DeepConf)",
    link: "5aa9d7018ab0",
    date: "August 2025",
    description:
      "A test-time method designed to enhance the reasoning efficiency and performance of LLMs. It leverages model-internal confidence signals to dynamically filter out low-quality reasoning traces during or after generation, reducing computational overhead and improving accuracy across various reasoning tasks and models, including Qwen3 and GPT-OSS series.",
    tags: ["Language Models", "LLM for Math", "Reasoning"],
  },
  {
    title: "Reasoning Vectors",
    link: "94cfbe4387bb",
    date: "September 2025",
    description:
      "Introduces a method for extracting and transferring reasoning capabilities between large language models using a \"reasoning vector\". This vector, calculated as the difference between a reinforcement learning-optimized model and a supervised fine-tuned model, can be added to other instruction-tuned models to improve their performance on reasoning benchmarks like GSM8K, HumanEval, SciQ, and BigBenchHard, demonstrating a way to reuse existing computational investments.",
    tags: ["Language Models", "LLM for Math", "Reasoning", "Model Merging"],
  },
  {
    title: "AI-Augmented Textbook (Learn Your Way)",
    link: "97e47252096e",
    date: "September 2025",
    description:
      "An AI-augmented textbook system that leverages personalized content regeneration and diverse presentation formats like audio lessons and narrated slides, empowering learners with agency over their learning path and demonstrating improved learning outcomes compared to standard digital textbooks.",
    tags: ["Language Models", "Gemini", "Agentic Systems"],
  },
  {
    title: "Smol2Operator",
    link: "3eb931dc6aa6",
    date: "September 2025",
    description:
      "A comprehensive approach to training vision-language models for GUI automation, transforming a model with zero grounding capabilities into an agentic coder. It involves a multi-phase training strategy, including data transformation to create a unified action space and supervised fine-tuning to instill grounding capabilities and enhance agentic reasoning, with all training code, data processing pipelines, datasets, and the trained model being open-sourced to foster further research.",
    tags: ["Multimodal Models", "GUI Automation"],
  },
  {
    title: "What Characterizes Effective Reasoning",
    link: "8cf140bdb4e1",
    date: "September 2025",
    description:
      "Investigates what characterizes effective chain-of-thought reasoning in large reasoning models across math and scientific tasks. It finds that longer CoTs and higher review ratios are negatively associated with accuracy, while the Failed-Step Fraction (FSF), a measure of failed reasoning branches, robustly predicts correctness. Interventions show that FSF-based reranking improves accuracy and removing failed branches enhances subsequent reasoning, suggesting that models are biased by earlier mistakes.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "Fathom-DeepResearch",
    link: "c022d3fa6863",
    date: "September 2025",
    description:
      "An agentic system composed of Fathom-Search-4B, a DeepSearch model optimized for evidence-based investigation through web search, and Fathom-Synthesizer-4B, which converts DeepSearch traces into structured DeepResearch reports.",
    tags: ["Language Models", "Agentic Systems"],
  },
  {
    title: "A single character can make or break your LLM evals",
    link: "8741757cd6c3",
    date: "September 2025",
    description:
      "Investigates the impact of the single-character delimiter used to separate demonstration examples in LLM prompts, revealing that this seemingly minor choice can significantly affect model performance, leading to performance variations of up to ±23% on benchmarks like MMLU.",
    tags: ["LLM Evaluation"],
  },
  {
    title: "FusioN",
    link: "0c884d0a465c",
    date: "October 2025",
    description:
      "A method that synthesizes information from multiple LLM-generated candidates to create a single, higher-quality answer, outperforming the traditional Best-of-N (BoN) approach in both test-time scaling (Multiple samples are generated and combined from a single model during testing) and synthetic data generation (Samples from diverse teacher models are fused to enhance a student model).",
    tags: ["Language Models", "Agentic Systems"],
  },
  {
    title: "Art of Asking",
    link: "604ba808ff26",
    date: "October 2025",
    description:
      "Proposes a lightweight prompt-space optimization framework that systematically transforms translated prompts along three dimensions: Naturalness, Cultural Adaptation, and Difficulty Enhancement using an off-the-shelf multilingual LLM for 12 languages across 7 families.",
    tags: ["Prompt Optimization", "Multilingual Models"],
  },
  {
    title: "UserLM",
    link: "33c5a51525bd",
    date: "October 2025",
    description:
      "Purpose-built language models post-trained to simulate human users in multi-turn conversations, addressing the shortcomings of using assistant LMs as user simulators, the approach leverages real human-assistant conversations as training data and “flips the dialogue” to train the UserLM.",
    tags: ["Language Models"],
  },
  {
    title: "olmOCR 2",
    link: "33fbf89757eb",
    date: "October 2025",
    description:
      "A specialized vision language model trained using reinforcement learning with verifiable rewards based on binary unit tests.",
    tags: ["Language Models", "Multimodal Models", "OCR"],
  },
  {
    title: "DeepSeek-OCR",
    link: "d7e1c19499d7",
    date: "October 2025",
    description:
      "A VLM designed to explore visual modality as an efficient compression medium for textual information in LLMs achieving high OCR decoding precision with significant token reduction (7-20x). It introduces DeepEncoder, a novel architecture that maintains low activation memory and minimal vision tokens even with high-resolution inputs.",
    tags: ["Language Models", "Multimodal Models", "OCR"],
  },
  {
    title: "Mellum",
    link: "765aef2f7e6c",
    date: "October 2025",
    description:
      "A family of open-weight, 4B-parameter code completion models designed by JetBrains for interactive use in IDEs, specifically optimized for multi-line, in-editor completion with low latency and a compact size.",
    tags: ["Language Models", "LLM for Code", "JetBrains"]
  },
  {
    title: "GenCluster",
    link: "8ad12cc83bac",
    date: "October 2025",
    description:
      "A test-time compute framework that combines large-scale generation, behavioral clustering, ranking, and a round-robin submission strategy to efficiently explore diverse solution spaces under limited validation budgets to attain IOI gold-level performance using open-weight models.",
    tags: ["Language Models", "Competitive LM"]
  },
  {
    title: "Artificial Hivemind",
    link: "1615e8079c92",
    date: "October 2025",
    description:
      "LLMs often give similar answers, even to open-ended and creative questions, which could make everyone think alike over time, a problem called the \"Artificial Hivemind\". To study and fix this, this work created the Infinity-Chat dataset with 26K real questions and 31K human ratings, showing that these AI models don’t reflect the variety of human opinions and preferences as well as we might hope.",
    tags: ["Language Models"],
  },
  {
    title: "Nemotron-Parse 1.1",
    link: "e94225fc944d",
    date: "November 2025",
    description:
      "A lightweight document parsing and OCR model that follows an encoder-decoder architecture with 885M parameters, including a compact 256M-parameter language decoder.",
    tags: ["Language Models", "Multimodal Models", "OCR"],
  },
  {
    title: "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models",
    link: "28ea687d27ae",
    date: "December 2025",
    description:
      "Investigates the interplay between pre-training, mid-training, and RL in shaping reasoning capabilities of language models. Through a controlled experimental framework with synthetic reasoning tasks, they demonstrate that RL yields genuine reasoning gains only when pre-training leaves sufficient headroom and RL data target the model's edge of competence, while mid-training significantly enhances performance under fixed compute.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "DeepSeek-OCR 2",
    link: "3478359cd7bc",
    date: "January 2026",
    description:
      "A vision-language model system built around a new encoder architecture called DeepEncoder V2. The core idea is to enable causal, semantics-driven reordering of visual tokens before they are passed to an LLM, in contrast to conventional encoders that process image patches in a fixed raster-scan order (top-left to bottom-right).",
    tags: ["Language Models", "Multimodal Models", "OCR"],
  },
  {
    title: "How2Everything",
    link: "baef4f7ae61f",
    date: "February 2026",
    description:
      "A scalable system designed to evaluate and improve goal-conditioned, step-by-step procedure generation by LLMs. It consists of: How2Mine, a pipeline that extracts and refines 351K procedures from 980K web documents across 14 topics; How2Bench, a 7K-example evaluation set for benchmarking; and How2Score, an LLM-based protocol that detects critical procedural failures, distilled into a reproducible 8B model called How2Judge.",
    tags: ["Language Models"]
  },
  {
    title: "HumanLM",
    link: "6ec69f688a7d",
    date: "February 2026",
    description:
      "A training framework for large language model-based user simulators that goes beyond imitating surface-level language patterns by generating natural-language latent states such as beliefs, emotions, and stances that psychologically drive real user responses. These latent states are aligned with ground truth user replies through reinforcement learning.",
    tags: ["Language Models"],
  },
  {
    title: "NuExtract 3.0",
    link: "f722082999b5#5c4f",
    date: "March 2026",
    description:
      "A 4B reasoning-enabled vision-language model built on Qwen 3.5-4B, specialized in document extraction, unifying both structured extraction (documents to JSON) and content extraction (OCR, documents to Markdown).",
    tags: ["Language Models", "Multimodal Models", "OCR", "Document Understanding"],
  },
  {
    title: "OpenAI Privacy Filter",
    link: "04d7eae93107",
    date: "April 2026",
    description:
      "A small, efficient, bidirectional token-classification model developed for detecting and redacting personally identifiable information (PII) in unstructured text, featuring a 1.5 billion parameter architecture with 50 million active parameters, can process up to 128,000 token contexts.",
    tags: ["Language Models", "Privacy"],
  },
  {
    title: "Mellum 2",
    link: "7c59fdbfb6e6",
    date: "May 2026",
    description:
      "An open-weight 12B-parameter MoE language model from JetBrains, with 2.5B active parameters per token, specialized in software engineering tasks including code generation and editing, debugging, multi-step reasoning, tool use and function calling, agentic coding, and conversational programming assistance.",
    tags: ["Language Models", "LLM for Code", "JetBrains", "Mixture of Experts (MoE)"]
  },
  {
    title: "Compress Distil",
    link: "c5f78c8c8a18",
    date: "June 2026",
    description:
      "A pipeline that generates correct long chain-of-thought traces with a large teacher model, rewrites them using instruction-tuned compressor models, and fine-tunes student models on compressed traces maintaining up to 96% of the accuracy of raw traces.",
    tags: ["Language Models"]
  },
  {
    title: "Shieldstral",
    link: "535b8ff3209b",
    date: "July 2026",
    description:
      "A 3B-parameter policy-adaptive multimodal safety classifier built on Ministral-3B, which formulates content moderation as a binary question-answering task, unifying diverse moderation tasks into a single yes/no problem.",
    tags: ["Language Models", "Multimodal Models", "Safety"],
  },
  {
    title: "Is One Layer Enough",
    link: "36b5241b379b",
    date: "July 2026",
    description:
      "Shows that most RL gains are highly concentrated in a small subset, often just a single layer, typically located in the middle of the network while layers near the input and output ends contribute substantially less.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "Passive Skill Distillation",
    link: "481e342aa9d1",
    date: "August 2026",
    description:
      "Compiles reusable, natural-language procedural skills from a small corpus of existing agentic task trajectories using a coding agent, and injects these skills into non-reasoning language models’ prompts, recovering 55%–100%+ of the performance gap between non-reasoning and reasoning modes on multi-step agentic benchmark.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "SFT Conflicts, RL Coexists",
    link: "1ecd4a2d9bd8",
    date: "August 2026",
    description:
      "Finds that SFT suffers from severe task conflicts and performance collapse in multi-stage training, while RL enables stable and cumulative improvements due to sparse and approximately orthogonal parameter updates across tasks.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "Revisiting Complete Reasoning Traces for Post-Training",
    link: "9eb91bf0b897",
    date: "September 2026",
    description:
      "Shows that full reasoning trajectories provide only limited benefit for post-training LLMs, whereas partial or endpoint trajectories, even with heavy truncation, are highly effective.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "UserLM 2.0",
    link: "8a4890ecf16a",
    date: "October 2026",
    description:
      "A user simulator model developed using reinforcement learning to jointly optimize for task intent adherence (task fidelity) and behavioral naturalness by rewarding these qualities during training. It operationalizes naturalness through a lightweight, adversarially-trained discriminator.",
    tags: ["Language Models"],
  },
  {
    title: "Single Action Compaction",
    link: "05e0aa344e3a",
    date: "November 2026",
    description:
      "Shows that through frequent compaction, across a broad range of long-horizon and long-input tasks the frontier language models sacrifice little to no task accuracy when maintaining short contexts. LLM performance does not collapse on long-horizon software engineering tasks even when taking at most one action per context, and based on that outlines the concept of semantic state space models (SSSMs).",
    tags: ["Language Models", "Agentic Systems"],
  }
];
