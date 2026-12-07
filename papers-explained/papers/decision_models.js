const decision_models = [
  {
    title: "Releasing the Inner Jev",
    link: "71e57afc0834",
    date: "October 2026",
    description:
      "This work shows that existing open instruction-tuned language models can achieve comparable performance without any additional training by reading out answers from letters in the model’s output logits at the last token position and a simple supervised fine-tuning recipe can improve their performance further.",
    tags: ["Language Models", "Reasoning"],
  },
  {
    title: "Drex",
    link: "f5a6ccb325ed",
    date: "November 2026",
    description:
      "A family of four open decision models designed to answer questions by returning a probability distribution over user-supplied options without autoregressive decoding, thus offering fast, and calibrated responses.",
    tags: ["Language Models", "Decision Models"],
  },
  {
    title: "GLiDE",
    link: "d82fd9f1d346",
    date: "November 2026",
    description:
      "A family of decision models (ranging from 0.4B to 27B) that score candidate answers in a single forward pass, distilling the benefits of multi-step reasoning into fast, direct inference. It is built on Qwen’s hybrid architecture with bidirectional interactions and trained through soft-target distillation from reasoning models plus progressive post-training.",
    tags: ["Language Models", "Decision Models", "Distillation"],
  },
  {
    title: "Cosine Decision Head",
    link: "70581157776a",
    date: "November 2026",
    description:
      "Investigates typed-decision models, which provide structured outputs (like yes/no, choices, or scores) directly usable by software. The study systematically compares several open architectures by standardizing backbones, data, and recipes, finding that head complexity has negligible impact on accuracy, prompt regime affects speed but not accuracy, and backbone scale is most critical. A minimal cosine head matches a much larger head's performance, and a 27B backbone with these insights achieves top scores on key benchmarks (DecideBench, JevBench, Decision Index, and coherence JevBench)",
    tags: ["Language Models", "Decision Models"],
  },
];

