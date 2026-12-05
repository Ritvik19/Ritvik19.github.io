const retrieval_and_representation_learning = [
  {
    title: "SimCLR",
    link: "191ecf19d2fc",
    date: "February 2020",
    description:
      "A simplified framework for contrastive learning that optimizes data augmentation composition, introduces learnable nonlinear transformations, and leverages larger batch sizes and more training steps.",
    tags: ["Representation Learning"],
  },
  {
    title: "Dense Passage Retriever",
    link: "c4742fdf27ed",
    date: "April 2020",
    description:
      "Shows that retrieval can be practically implemented using dense representations alone, where embeddings are learned from a small number of questions and passages by a simple dual encoder framework.",
    tags: ["Retrieval"],
  },
  {
    title: "ColBERT",
    link: "fe2fd0509649",
    date: "April 2020",
    description:
      "Introduces a late interaction architecture that adapts deep LMs (in particular, BERT) for efficient retrieval.",
    tags: ["Retrieval"],
  },
  {
    title: "SimCLRv2",
    link: "bc3fe72b8b48",
    date: "June 2020",
    description:
      "A Semi-supervised learning framework which uses unsupervised pre training followed by supervised fine-tuning and distillation with unlabeled examples.",
    tags: ["Representation Learning"],
  },
  {
    title: "CLIP",
    link: "f9873c65134",
    date: "February 2021",
    description:
      "A vision system that learns image representations from raw text-image pairs through pre-training, enabling zero-shot transfer to various downstream tasks.",
    tags: ["Representation Learning"],
  },
  {
    title: "ColBERTv2",
    link: "7d921ee6e0d9",
    date: "December 2021",
    description:
      "Couples an aggressive residual compression mechanism with a denoised supervision strategy to simultaneously improve the quality and space footprint of late interaction.",
    tags: ["Retrieval"],
  },
  {
    title: "CLAP",
    link: "3d13ce1e0b40",
    date: "June 2022",
    description:
      "Learns audio concepts from natural language supervision by connecting language and audio using two encoders namely CNN14 and BERT and contrastive learning g to bring audio and text descriptions into a joint multimodal space.",
    tags: ["Representation Learning", "Multimodal Models", "Audio Models"],
  },
  {
    title: "Matryoshka Representation Learning",
    link: "e7a139f6ad27",
    date: "May 2022",
    description:
      "Encodes information at different granularities and allows a flexible representation that can adapt to multiple downstream tasks with varying computational resources using a single embedding.",
    tags: ["Representation Learning"],
  },
  {
    title: "E5",
    link: "75ea1519efad",
    date: "December 2022",
    description:
      "A family of text embeddings trained in a contrastive manner with weak supervision signals from a curated large-scale text pair dataset CCPairs.",
    tags: ["Representation Learning"],
  },
  {
    title: "SigLIP",
    link: "011c48f9d448",
    date: "March 2023",
    description:
      "A simple pairwise Sigmoid loss function for Language-Image Pre-training that operates solely on image-text pairs, allowing for larger batch sizes and better performance at smaller batch sizes.",
    tags: ["Representation Learning", "Multimodal Models"],
  },
  {
    title: "Jina Embeddings v1",
    link: "33336e9efb0f",
    date: "July 2023",
    description:
      "Contrastively fine tuned T5 encoder on curated high quality pairwise and triplet data specifically to sensitize the models to distinguish negations of statements from confirming statements.",
    tags: ["Representation Learning"],
  },
  {
    title: "Meta CLIP",
    link: "29a47642feff",
    date: "September 2023",
    description:
      "A transparent data-curation approach that starts from a raw web data pool (e.g., CommonCrawl) and uses metadata derived from CLIP’s concepts (queries/visual concepts) to select and balance a subset of image–text pairs over this metadata distribution, instead of relying on black-box CLIP-score filtering. MetaCLIP data significantly outperforms CLIP’s original WIT400M and LAION on zero-shot ImageNet and other benchmarks.",
    tags: ["Representation Learning", "Multimodal Models"],
  },
  {
    title: "Jina Embeddings v2",
    link: "c5d540a9154f",
    date: "October 2023",
    description:
      "An open-source text embedding model capable of accommodating up to 8192 tokens, trained by pre-training a modified BERT from scratch before fine tuning for embeddings objectives.",
    tags: ["Representation Learning"],
  },
  {
    title: "SynCLR",
    link: "85b50ef0081b",
    date: "December 2023",
    description:
      "A visual representation learning method that leverages generative models to synthesize large-scale curated datasets without relying on any real data.",
    tags: ["Representation Learning"],
  },
  {
    title: "E5 Mistral 7B",
    link: "23890f40f83a",
    date: "December 2023",
    description:
      "Leverages proprietary LLMs to generate diverse synthetic data to fine tune open-source decoder-only LLMs for hundreds of thousands of text embedding tasks.",
    tags: ["Representation Learning"],
  },
  {
    title: "Nomic Embed Text v1",
    link: "8ccae819dac2",
    date: "February 2024",
    description:
      "A 137M parameter, open-source English text embedding model with an 8192 context length that outperforms OpenAI's models on both short and long-context tasks.",
    tags: ["Representation Learning"],
  },
  {
    title: "Nomic Embed Text v1.5",
    link: "8ccae819dac2#2119",
    date: "February 2024",
    description:
      "An advanced text embedding model that utilizes Matryoshka Representation Learning to offer flexible embedding sizes with minimal performance trade-offs",
    tags: ["Representation Learning"],
  },
  {
    title: "Jina Bilingual Embeddings",
    link: "39960d6f7a7c",
    date: "February 2024",
    description:
      "A suite of bilingual text embedding models that support up to 8192 tokens, trained by pre-training a modified bilingual BERT from scratch before fine tuning for embeddings objectives.",
    tags: ["Representation Learning"],
  },
  {
    title: "Jina Reranker",
    link: "daf6fdf8b2a6",
    date: "February 2024",
    description:
      "A neural reranking model that enhances search and RAG systems by reordering retrieved documents for better alignment with search query terms.",
    tags: ["Retrieval", "Reranking"],
  },
  {
    title: "Gecko",
    link: "8889158b17e6",
    date: "March 2024",
    description:
      "A 1.2B versatile text embedding model achieving strong retrieval performance by distilling knowledge from LLMs into a retriever.",
    tags: ["Representation Learning", "Retrieval"],
  },
  {
    title: "NV Embed",
    link: "48bd25d83258",
    date: "May 2024",
    description:
      "Introduces architectural innovations and training recipe to significantly enhance LLMs performance in general-purpose text embedding tasks.",
    tags: ["Representation Learning", "Nvidia"],
  },
  {
    title: "Nomic Embed Vision v1 and v1.5",
    link: "8ccae819dac2#486b",
    date: "June 2024",
    description:
      "Aligns a Vision Encoder with the existing text encoders without destroying the downstream performance of the text encoder, to attain a unified multimodal latent space.",
    tags: ["Representation Learning", "Multimodal Models"],
  },
  {
    title: "Document Screenshot Embedding",
    link: "792cb286643c",
    date: "June 2024",
    description:
      "A novel retrieval method that uses large vision-language models (like the fine-tuned Phi-3-vision) to encode document screenshots directly into dense vectors, bypassing the need for content extraction and preserving all information (text, images, layout), allowing unified retrieval across diverse document formats and modalities.",
    tags: ["Retrieval", "Multimodal Models"],
  },
  {
    title: "ColPali",
    link: "b3be70cbe252",
    date: "June 2024",
    description:
      "A retrieval model based on PaliGemma to produce high-quality contextualized embeddings solely from images of document pages, and employees late interaction allowing for efficient and effective visually rich document retrieval.",
    tags: ["Retrieval", "Multimodal Models"],
  },
  {
    title: "Jina Reranker v2",
    link: "daf6fdf8b2a6#4405",
    date: "June 2024",
    description:
      "Builds upon Jina Reranker v1 by adding multilingual support, function-calling capabilities, structured data querying, code retrieval, and ultra-fast inference.",
    tags: ["Retrieval", "Reranking"],
  },
  {
    title: "E5-V",
    link: "9947d3925802",
    date: "July 2024",
    description:
      "A framework that adapts Multimodal Large Language Models for achieving universal multimodal embeddings by leveraging prompts and single modality training on text pairs, which demonstrates strong performance in multimodal embeddings without fine-tuning and eliminates the need for costly multimodal training data collection.",
    tags: ["Representation Learning", "Multimodal Models"],
  },
  {
    title: "Matryoshka Adaptor",
    link: "c22f76488959",
    date: "July 2024",
    description:
      "A framework designed for the customization of LLM embeddings, facilitating substantial dimensionality reduction while maintaining comparable performance levels.",
    tags: ["Representation Learning"],
  },
  {
    title: "Jina Embeddings v3",
    link: "9c38c9f69766",
    date: "September 2024",
    description:
      "A text embedding model with 570 million parameters that supports long-context retrieval tasks up to 8192 tokens, includes LoRA adapters for various NLP tasks, and allows flexible output dimension reduction from 1024 down to 32 using Matryoshka Representation Learning.",
    tags: ["Representation Learning"],
  },
  {
    title: "vdr embeddings",
    link: "1482b79e12a4",
    date: "January 2025",
    description:
      "Embedding models designed for visual document retrieval. Trained on a large synthetic dataset using a DSE approach, improving retrieval quality, in cross-lingual scenarios and for visual-heavy documents, and support Matryoshka Representation Learning for reduced vector size with minimal performance impact.",
    tags: [
      "Retrieval",
      "Representation Learning",
      "Multimodal Models",
      "Multilingual Models",
    ],
  },
  {
    title: "mmE5",
    link: "3839eed789fe",
    date: "February 2025",
    description:
      "A multimodal multilingual E5 model trained on synthetic datasets generated by a novel framework focusing on broad scope (diverse tasks, modalities, and 93 languages), robust cross-modal alignment (deep thinking process within a single MLLM pass), and high fidelity (real images, self-evaluation, and refinement).",
    tags: [
      "Representation Learning",
      "Multimodal Models",
      "Multilingual Models",
    ],
  },
  {
    title: "SigLIP 2",
    link: "dba08ff09559",
    date: "February 2025",
    description:
      "A family of multilingual vision-language encoders improving upon the original SigLIP by incorporating captioning-based pretraining, self-supervised losses (self-distillation, masked prediction), and online data curation, offering various sizes (ViT-B/32, B/16, L, So400m, g), native aspect ratio preservation (NaFlex variant).",
    tags: [
      "Representation Learning",
      "Multimodal Models",
      "Multilingual Models",
    ],
  },
  {
    title: "Gemini Embedding",
    link: "324982aeb756",
    date: "March 2025",
    description:
      "Initialized from Google's Gemini LLM, generates generalizable embeddings for multilingual text and code by leveraging Gemini's knowledge and a curated training dataset enhanced with Gemini-generated synthetic data and filtering.",
    tags: ["Representation Learning", "Multilingual Models"],
  },
  {
    title: "ReasonIR",
    link: "7ae7a6ceb54b",
    date: "April 2025",
    description:
      "A novel bi-encoder retriever specifically trained for reasoning-intensive tasks using a synthetic data generation pipeline, to create challenging queries paired with relevant documents and plausibly related but unhelpful hard negatives. It is trained on this synthetic data and existing public datasets.",
    tags: ["Retrieval", "Representation Learning", "Reasoning"],
  },
  {
    title: "Hard Negative Mining for Domain-Specific Retrieval",
    link: "a334df3c97fa",
    date: "May 2025",
    description:
      "Addresses the challenge of retrieving accurate, domain-specific information in enterprise search systems, by dynamically selecting semantically challenging but contextually irrelevant documents to improve re-ranking models. The method integrates diverse embedding models, performs dimensionality reduction, and employs a unique hard negative selection process to ensure computational efficiency and semantic precision.",
    tags: ["Retrieval"],
  },
  {
    title: "Jina Embeddings v4",
    link: "9d266f0a6138",
    date: "June 2025",
    description:
      "A 3.8B multimodal embedding model based on Qwen2.5-VL that unifies text and image representations using a novel architecture supporting both single-vector and multi-vector embeddings. It incorporates task-specific LoRA adapters to optimize performance across diverse retrieval scenarios.",
    tags: ["Representation Learning", "Multimodal Models"]
  },
  {
    title: "GloVe 2024",
    link: "8c935a8ac58a",
    date: "July 2025",
    description:
      "This report documents and evaluates new 2024 English GloVe models, addressing the need for updated word embeddings due to language evolution since the original 2014 models. The 2024 models, trained using Wikipedia, Gigaword, and a subset of Dolma, incorporate new culturally and linguistically relevant words, perform comparably on structural tasks, and demonstrate improved performance on recent NER datasets.",
    tags: ["Representation Learning"]
  },
  {
    title: "Meta CLIP 2",
    link: "804c9e9c100f",
    date: "July 2025",
    description:
      "A worldwide CLIP training recipe that extends Meta CLIP’s English-only data curation to 300+ languages using Wikipedia and multilingual WordNet, with per-language substring matching and balancing to create a controlled, concept-balanced distribution from native, non-English alt-texts without machine translation, private data, or distillation.",
    tags: ["Representation Learning", "Multimodal Models", "Multilingual Models"]
  },
  {
    title: "Jina Code Embeddings",
    link: "0a6c9ad05bbd",
    date: "August 2025",
    description:
      "A novel code embedding model suite designed to retrieve code from natural language queries, perform technical question-answering, and identify semantically similar code snippets across programming languages. It makes use of an autoregressive backbone (Qwen2.5-Coder) pre-trained on both text and code, generating embeddings via last-token pooling",
    tags: ["Representation Learning", "Code Models"]
  },
  {
    title: "EmbeddingGemma",
    link: "076b2bc8b460",
    date: "September 2025",
    description:
      "A lightweight (300M parameter) open text embedding model based on the Gemma 3 language model family using encoder-decoder initialization, geometric embedding distillation, a spread-out regularizer, and checkpoint merging from varied, optimized mixtures.",
    tags: ["Representation Learning"]
  },
  {
    title: "Jina Reranker v3",
    link: "c45f2830754e",
    date: "September 2025",
    description:
      "A 0.6B parameter multilingual document reranker introduces a novel last but not late interaction. It conducts causal self-attention between query and documents within the same context window, enabling rich cross-document interactions before extracting contextual embeddings from the last token of each document.",
    tags: ["Retrieval", "Reranking"]
  },
  {
    title: "ModernVBERT",
    link: "05494fe9f391",
    date: "September 2025",
    description:
      "A compact 250M-parameter vision-language encoder designed for efficient visual document retrieval. Through controlled experiments, the authors identify key design choices that significantly impact retrieval performance, such as attention masking, image resolution, modality alignment data regimes, and late interaction centered contrastive objectives.",
    tags: ["Retrieval", "Multimodal Models"]
  },
  {
    title: "PPLX Embedding",
    link: "706ce04596af",
    date: "February 2026",
    description:
      "A family of multilingual embedding models built by converting a causally masked LLM into a bidirectional diffusion-pretrained encoder, then training it with multi-stage contrastive learning on large-scale question-document and triplet data for web-scale retrieval. Two variants are released at 0.6B and 4B parameters, pplx-embed-v1 for standard retrieval and pplx-embed-context-v1 for contextualized passage embeddings that incorporate global document context.",
    tags: ["Representation Learning", "Multilingual Models", "Retrieval"]
  },
  {
    title: "Jina Embeddings v5 Text",
    link: "09ac59ff93b7",
    date: "February 2026",
    description:
      "A family of compact text embedding models trained using a novel method that combines model distillation with task-specific contrastive loss, supporting long inputs, multiple languages, and robustness to truncation and quantization.",
    tags: ["Representation Learning", "Multilingual Models"]
  },
  {
    title: "Is Grep All You Need",
    link: "5b10a6e92f77",
    date: "May 2026",
    description:
      "Compares grep and vector retrieval across custom (Chronos) and provider-native CLI harnesses (Claude Code, Codex, Gemini CLI), evaluating both inline tool results and file-based result presentation, and examining performance as irrelevant corpus noise increases. Results show grep tends to yield higher accuracy than vector search, yet overall performance is strongly affected by harness and tool-calling style.",
    tags: ["Language Models", "Retrieval"],
  },
  {
    title: "Jina Embeddings v5 Omni",
    link: "1a08a156e52e",
    date: "May 2026",
    description:
      "A multimodal embedding approach that extends Jina Embeddings v5 Text models to encode text, image, audio, and video into a unified semantic space by adding frozen non-text encoders and training only the small connecting components.",
    tags: ["Representation Learning", "Multimodal Models"]
  },
  {
    title: "Gemini Embedding 2",
    link: "a9e9ed849227",
    date: "June 2026",
    description:
      "Natively multimodal embedding model built on the Gemini architecture that maps text, images, video, audio, and PDFs into a single unified embedding space across 100+ languages, supports interleaved multimodal inputs, and uses Matryoshka Representation Learning to flexibly scale embedding dimensions.",
    tags: ["Representation Learning", "Multimodal Models", "Multilingual Models"]
  },
  {
    title: "EmbeddingGemma 2",
    link: "e1b30d1d6db9",
    date: "October 2026",
    description:
      "A 744M-parameter open multimodal embedding model that natively maps text, images, audio, video, and mixed combinations into a unified embedding space, using a modular architecture with separate modality encoders (text, vision, audio) feeding into a shared bidirectional transformer backbone. It introduces innovations like simplified per-layer embeddings, a multi-stage curriculum with modality and objective progression, outperforming both specialist and much larger models.",
    tags: ["Representation Learning", "Multimodal Models"]
  }
];
