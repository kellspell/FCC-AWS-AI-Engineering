# FCC AWS AI Engineering

A comprehensive, hands-on course covering AI Engineering on AWS, from foundational concepts like embeddings and tokenization to advanced agentic systems with multimodal retrieval, voice output, and autonomous agent frameworks.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Subfolders](#subfolders)
  - [01 - Embeddings](#01---embeddings)
  - [02 - Multimodal LLMs](#02---multimodal-llms)
  - [03 - Multimodal RAG](#03---multimodal-rag)
  - [04 - Knowledge Base Agents](#04---knowledge-base-agents)
  - [05 - Multimodal RAG with ColPali](#05---multimodal-rag-with-colpali)
  - [06 - Agents with RAG](#06---agents-with-rag)
  - [07 - RAG Evaluation](#07---rag-evaluation)
  - [08 - Strands Demo](#08---strands-demo)
- [AWS Services Used](#aws-services-used)
- [Tools & Libraries](#tools--libraries)
- [Environment Setup](#environment-setup)

---

## Project Overview

This project is a structured learning path for building AI-powered applications on AWS. It covers:

- How text and images are tokenized and embedded for use by LLMs
- Multimodal models that process text, images, and video together
- Retrieval-Augmented Generation (RAG) pipelines using both standard and vision-based retrieval
- Agentic systems that orchestrate multi-step tasks using AWS Bedrock Agents and CrewAI
- Evaluation of RAG quality using the RAGAS framework
- Advanced agent frameworks (Strands Agents SDK) for voice-enabled, agentic workflows

---

## Subfolders

### 01 - Embeddings

**Path:** `01-embeddings/`

**Notebooks:**
- `embedding-for-nlp.ipynb` — Builds tokenization and embedding from scratch for NLP using PyTorch. Covers regex-based tokenizers, BPE via tiktoken, sliding-window data loading, and positional embeddings.
- `embeddings-with-bedrock.ipynb` — Generates text embeddings via Amazon Bedrock, explores available embedding models, and computes cosine similarity between sentence pairs.

**Dataset:** `the-verdict.txt` — Short story used as the raw text corpus.

**Core Concepts:**
- Tokenization (custom + BPE via tiktoken/GPT-2)
- Vocabulary building, token IDs, and special tokens (`<|endoftext|>`, `<|unk|>`)
- Token embeddings + positional embeddings
- Sliding-window dataset construction with PyTorch `DataLoader`
- Amazon Titan Embed Text v2 (256, 384, 1024 dimensions)
- Vector normalization and cosine similarity

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `torch` (PyTorch) | Embedding layers, DataLoader |
| `tiktoken` | GPT-2 BPE tokenizer |
| `boto3` | AWS SDK |
| `AWS Bedrock` (`bedrock-runtime`) | Model invocation |
| `amazon.titan-embed-text-v2:0` | Text embedding model |
| `numpy` | Vector math / cosine similarity |
| `python-dotenv` | AWS credential loading |

---

### 02 - Multimodal LLMs

**Path:** `02-multimodal-llm/`

**Notebooks:**
- `00_Introduction_MultimodalLLM.ipynb` — Covers Vision Transformers (ViT), CLIP, SBERT, OpenCLIP, BLIP-2, and multimodal embedding concepts.
- `01_Amazon_Nova.ipynb` — Demonstrates synchronous and streaming API calls to Amazon Nova models for text, image, and video understanding.

**Core Concepts:**
- Vision Transformer (ViT) — image patching and linear projection
- CLIP (Contrastive Language-Image Pretraining) — shared vector space for text and images
- OpenCLIP and SBERT for cross-modal search
- BLIP-2 — Q-Former bridging frozen ViT and a frozen LLM
- Amazon Nova model family: Micro (text only), Lite (multimodal), Pro (advanced reasoning)
- Image captioning, visual question answering
- Video understanding via base64 or Amazon S3 URI
- Streaming inference with `invoke_model_with_response_stream`

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `transformers` (HuggingFace) | CLIP, BLIP-2 models |
| `sentence-transformers` | SBERT + CLIP-based models |
| `PIL` (Pillow) | Image loading and preprocessing |
| `sklearn` | Cosine similarity, MinMaxScaler |
| `torch` (PyTorch) | Model inference |
| `boto3` | AWS SDK |
| `AWS Bedrock` (`bedrock-runtime`) | Model invocation |
| `amazon.nova-lite-v1:0` | Multimodal understanding (text/image/video) |
| `amazon.nova-pro-v1:0` | Advanced multimodal reasoning |
| `amazon.nova-micro-v1:0` | Fast text-only model |
| `openai/clip-vit-base-patch32` | CLIP embedding model |
| `Salesforce/blip2-opt-2.7b` | Image captioning model |

---

### 03 - Multimodal RAG

**Path:** `03-multimodal-rag/`

**Notebook:** `01_Multi_modal_RAG_Amazon_Bedrock_Nova.ipynb`

Implements a full Multimodal RAG pipeline on the "Attention Is All You Need" paper. Extracts text, tables, images, and page screenshots from a PDF, generates multimodal embeddings, stores them in FAISS, and uses Amazon Nova Pro to synthesize answers.

**Pipeline:**
1. Download PDF and extract text chunks, tables, images, and full-page screenshots using PyMuPDF and Tabula
2. Generate multimodal embeddings for all items (text + images) via Amazon Titan Multimodal Embeddings
3. Store embeddings in a FAISS vector index
4. On query: embed query → FAISS similarity search → retrieve top-k items → pass to Amazon Nova Pro for answer synthesis

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `langchain` / `langchain-aws` | RAG orchestration, `ChatBedrock` |
| `langchain-text-splitters` | Recursive text chunking |
| `faiss-cpu` | Vector similarity search |
| `PyMuPDF` (`pymupdf`) | PDF text, image, and page extraction |
| `tabula-py` | Table extraction from PDFs |
| `boto3` | AWS SDK |
| `AWS Bedrock` (`bedrock-runtime`) | Model invocation |
| `amazon.titan-embed-image-v1` | Multimodal embeddings (text + image) |
| `amazon.nova-pro-v1:0` | Answer synthesis |
| `numpy` | Embedding matrix operations |
| `tqdm` | Progress bars |
| `requests` | PDF download |
| `python-dotenv` | Credential management |

---

### 04 - Knowledge Base Agents

**Path:** `04-knowledge-base-agents/`

Automates the full insurance claim lifecycle using Amazon Bedrock Agents + Knowledge Bases. Agents can create new claims, send reminders, gather evidence, and query insurance FAQs via a Streamlit UI.

**Architecture:**
- **Amazon Bedrock Agent** orchestrates ReAct-style multi-step task execution
- **Action Groups** with Lambda-backed API endpoints (create claim, gather evidence, send reminder)
- **Amazon Bedrock Knowledge Base** backed by S3 + OpenSearch Serverless for RAG over claim documents
- **Streamlit frontend** with AWS SigV4 signing for secure API communication
- **CloudFormation** template for full infrastructure provisioning

**Action Group Lambdas:**
- `create_claim.py` — Creates a new insurance claim
- `gather_evidence.py` — Collects evidence for a claim
- `send_reminder.py` — Sends pending-document reminders to policyholders

**Tools & AWS Services:**
| Service / Tool | Purpose |
|---|---|
| `AWS Bedrock Agents` | Agent orchestration (ReAct prompting) |
| `AWS Bedrock Knowledge Bases` | Managed RAG over S3 documents |
| `Amazon S3` | Document storage (PDFs, DOCX, XLSX) |
| `Amazon OpenSearch Serverless` | Vector store for knowledge base |
| `AWS Lambda` | Action group business logic |
| `AWS CloudFormation` | Infrastructure as code |
| `Streamlit` | Frontend chat UI |
| `anthropic.claude-3-sonnet-20240229-v1:0` | Agent foundation model |
| `boto3` | AWS SDK |
| SigV4 (`sigv4.py`) | Authenticated API requests |

---

### 05 - Multimodal RAG with ColPali

**Path:** `05-multimodal-rag-with-colpali/`

**Notebook:** `01-multimodal-retrival-with-colpali-retreve-gen.ipynb`

Implements vision-based document retrieval where each document page is treated as an image and embedded using ColPali/ColQwen2. Queries are matched to the most visually relevant pages, and Amazon Nova generates the response.

**Core Concepts:**
- ColPali — vision-language model for page-level document embedding
- ColQwen2 — high-performance visual retrieval model
- No OCR required: retrieval happens at the image/page level
- Amazon Nova for answer generation from retrieved page images

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `colpali-engine` | ColPali / ColQwen2 embedding |
| `torch` (PyTorch) | Model inference |
| `transformers` | Model loading |
| `boto3` | AWS SDK |
| `AWS Bedrock` | Amazon Nova for generation |
| `amazon.nova-pro-v1:0` | Answer synthesis |
| Conda (`mlenv`, Python 3.12) | Environment management |

---

### 06 - Agents with RAG

**Path:** `06-agents-with-rag/`

**Notebooks:**
- `00-intro-agents.ipynb` — Intro to agents: LLM selection, basic agents, tool-enhanced agents, multi-agent systems, memory-enhanced agents
- `01-multimodal-retrival-with-colpali-retreve-gen.ipynb` — Multimodal retrieval with ColPali + vector indexing
- `02-multimodal-retrival-with-colpali-retreve-gen-agents-crewAI.ipynb` — Full agentic RAG pipeline with CrewAI, ColPali, Bedrock, and Amazon Nova

**Core Concepts:**
- CrewAI multi-agent orchestration with specialized agent roles
- ColPali for visual document retrieval
- Qdrant as the vector database
- Integration of Ollama for local LLM fallback
- DuckDuckGo search tool for web-augmented agents
- Agent memory and collaboration

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `crewai` / `crewai-tools` | Multi-agent orchestration |
| `colpali-engine` | Visual document embedding |
| `qdrant-client` | Vector database |
| `langchain` / `langchain-aws` | LLM chains and RAG helpers |
| `sentence-transformers` | Text embedding |
| `torch` / `transformers` | Model inference |
| `boto3` | AWS SDK |
| `AWS Bedrock` | Amazon Nova and Bedrock models |
| `ollama` | Local LLM support |
| `duckduckgo_search` | Web search tool |
| `pdf2image` / `Pillow` | PDF-to-image conversion |
| `scikit-learn` | Similarity metrics |

---

### 07 - RAG Evaluation

**Path:** `07-rag-evaluation/`

**Files:**
- `rag-eval.ipynb` — Builds a RAG pipeline over a 2023 Cricket World Cup Wikipedia page and evaluates it
- `create_vector_store.py` — Helper to build a FAISS index from an HTML source
- `utils.py` — Shared utility functions

**Core Concepts:**
- Loading HTML documents with `BSHTMLLoader`
- Chunking text and creating a FAISS vector store with Amazon Titan embeddings
- RAG pipeline: retrieve → augment prompt → generate answer with Claude
- Evaluation using the RAGAS framework (faithfulness, answer relevancy, context precision, etc.)

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `langchain` / `langchain-community` | Document loading, splitters, vector store |
| `langchain-aws` | `BedrockEmbeddings`, `ChatBedrock` |
| `faiss-cpu` | Vector similarity search |
| `ragas` | RAG evaluation metrics |
| `boto3` / `botocore` | AWS SDK |
| `anthropic.claude-3-sonnet-20240229-v1:0` | LLM for answer generation |
| `amazon.titan-embed-text-v2:0` | Text embedding model |
| `rank_bm25` | BM25 sparse retrieval |
| `nltk` / `spacy` | NLP preprocessing |
| `scikit-learn` | ML utilities |
| `rapidfuzz` | Fuzzy string matching |
| `pandas` | Data handling |
| `wikipedia` | Wikipedia data source |

---

### 08 - Strands Demo

**Path:** `08-strands-demo/`

A collection of demos using the **Strands Agents SDK** to build production-ready agentic AI applications. Three sub-projects are included:

#### Demo 1: Summary Speak (`demo-summary-speak/`)
A text-to-speech app powered by Claude that reads and summarizes documents, converting output to natural-sounding speech.

#### Demo 2: Manim Video Generation (`demo-manim-video-gen/`)
Generates mathematical animations using an MCP (Model Context Protocol) server backed by Manim. Features an interactive chat UI and real-time video rendering.

#### Demo 3: Voice-based Agentic RAG (`demo-agentic-voice-based-rag-with-vision-based-retrieval/`)
An end-to-end AI Tutor that combines:
- ColPali for vision-based page retrieval from textbook PDFs
- Qdrant for vector storage
- Amazon Bedrock / Ollama / GPT for reasoning
- Amazon Polly (via Strands tool) for voice output
- Strands Agents SDK for end-to-end orchestration

**Workflow:** PDF ingestion → ColPali embedding → Qdrant indexing → query retrieval → LLM reasoning → voice response via Amazon Polly

**Tools & APIs:**
| Tool / API | Purpose |
|---|---|
| `strands-agents` | Agent orchestration SDK |
| `strands-agents-tools` | Built-in tools (speak/Polly, file I/O, etc.) |
| `boto3` | AWS SDK |
| `AWS Bedrock` | LLM inference |
| `Amazon Polly` | Text-to-speech voice output |
| `colpali-engine` | Vision-based document embedding |
| `qdrant-client` | Vector database |
| `manim` | Mathematical animation rendering |
| `mcp` | Model Context Protocol server |
| `numpy` / `pandas` | Data utilities |
| `uv` | Fast Python package manager |

---

## AWS Services Used

| AWS Service | Where Used |
|---|---|
| **Amazon Bedrock** (`bedrock`, `bedrock-runtime`) | All modules — model listing, inference |
| **Amazon Nova** (Micro, Lite, Pro) | Modules 02, 03, 05, 06, 08 |
| **Amazon Titan Embed Text v2** | Modules 01, 07 |
| **Amazon Titan Multimodal Embeddings** | Module 03 |
| **Amazon Bedrock Agents** | Module 04 |
| **Amazon Bedrock Knowledge Bases** | Module 04 |
| **Amazon S3** | Module 04 (document storage, video input) |
| **Amazon OpenSearch Serverless** | Module 04 (vector store) |
| **AWS Lambda** | Module 04 (action group functions) |
| **AWS CloudFormation** | Module 04 (infrastructure provisioning) |
| **Amazon Polly** | Module 08 (voice output) |
| **Anthropic Claude 3 Sonnet** | Modules 04, 07 |

---

## Tools & Libraries

| Library | Version / Notes | Used In |
|---|---|---|
| `boto3` / `botocore` | AWS SDK for Python | All |
| `torch` (PyTorch) | Deep learning framework | 01, 02, 05, 06 |
| `tiktoken` | BPE tokenizer (GPT-2 compatible) | 01 |
| `transformers` | HuggingFace model hub | 02, 05, 06 |
| `sentence-transformers` | Sentence/image embeddings | 02, 06 |
| `langchain` / `langchain-aws` | RAG orchestration | 03, 07 |
| `faiss-cpu` | Vector similarity search | 03, 07 |
| `PyMuPDF` (`pymupdf`) | PDF parsing | 03 |
| `tabula-py` | PDF table extraction | 03 |
| `colpali-engine` | Visual document retrieval | 05, 06, 08 |
| `qdrant-client` | Vector database | 06, 08 |
| `crewai` / `crewai-tools` | Multi-agent framework | 06 |
| `ragas` | RAG evaluation framework | 07 |
| `strands-agents` | Agentic workflow SDK | 08 |
| `manim` | Mathematical animation | 08 |
| `mcp` | Model Context Protocol | 08 |
| `streamlit` | Web UI | 04 |
| `numpy` | Numerical computing | All |
| `pillow` (PIL) | Image handling | 02, 06 |
| `python-dotenv` | Environment variable management | All |
| `scikit-learn` | ML utilities | 02, 06, 07 |
| `rank_bm25` | BM25 sparse retrieval | 07 |
| `nltk` / `spacy` | NLP text processing | 07 |
| `ollama` | Local LLM server | 06, 08 |

---

## Environment Setup

Most notebooks use conda environments. A `.env` file at the project root stores AWS credentials:

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
```

Each subfolder may have its own `requirements.txt`. Refer to individual subfolder READMEs for module-specific setup steps.

**Recommended Python versions:**
- `3.10` — Modules 01–04, 07
- `3.12` — Modules 05, 06, 08 (ColPali / Strands)

**Quick start for most notebooks:**
```bash
pip install boto3 python-dotenv jupyter
```

For specific modules, install from their `requirements.txt`:
```bash
pip install -r <subfolder>/requirements.txt
```
