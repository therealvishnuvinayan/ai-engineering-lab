# AI Engineering Lab

Practical Python implementations of conversational AI, text classification, semantic search, and retrieval-augmented generation (RAG), with a roadmap toward AI agents and stateful workflows.

I'm building this repository as a hands-on AI engineering portfolio. It documents my progression from individual model interactions to applications that retrieve information, use tools, and manage context. Each module makes a core concept visible in code, with future work extending these foundations into agent systems.

**Current progress:** Four foundational modules implemented. Tool-using AI agents are the next milestone.

## Implemented modules

| Module | Implementation | Concepts demonstrated |
| --- | --- | --- |
| [Conversational chatbot](chat_bot.py) | Interactive CLI chat using Groq through the OpenAI Python SDK, with streamed responses and periodic conversation summarization. | System prompts, message history, streaming, tokenizer-based input limits, context management. |
| [Text classification](sentiment_analysis.py) | A Hugging Face zero-shot classification pipeline that scores text against `finance`, `health`, and `sports` labels. | Pretrained model inference, candidate labels, classification without task-specific training. |
| [Embeddings and semantic search](embedding.py) | Encodes sample sentences with `all-MiniLM-L6-v2` and retrieves the two closest matches to a query. Includes a separate cosine-similarity helper. | Vector representations, cosine similarity, ranking by meaning. |
| [Document question answering / RAG](rag.py) | Loads a PDF, chunks and embeds its text, stores it in Chroma, and retrieves context for an LLM response. | Document ingestion, chunking, persistent vector storage, retrieval, source-aware prompting. |

The classification file retains its original `sentiment_analysis.py` name and sentiment-prompt examples; its active implementation performs **topic classification**.

### Inside the RAG implementation

1. **Load:** Extract text from `symptoms.pdf`, preserving the filename and page number as metadata.
2. **Chunk:** Split documents into token-based chunks with a target size of 110 tokens and an overlap of 10.
3. **Embed and store:** Generate normalized MiniLM embeddings and persist them in a Chroma collection configured for cosine distance. Chunk IDs are derived from text content.
4. **Retrieve:** Select the three closest chunks for each question.
5. **Generate:** Send the retrieved text, page metadata, and retrieval scores to the LLM. The prompt requests source citations and an explicit fallback when the sources do not contain enough information.

The medical PDF provides sample content for a document-retrieval exercise. Citation and grounding behavior is requested through the prompt; answer quality has not yet been evaluated systematically.

## Roadmap

The implemented modules above form the foundation for the following learning milestones. These capabilities are planned and are not yet implemented in this repository.

| Milestone | Status | Planned focus |
| --- | --- | --- |
| AI agents | Next | Give an LLM access to tools and web search; explore tool selection, execution, and returning results to the model. |
| Structured output | Planned | Use prompts and schemas to produce predictable JSON responses that application code can consume and validate. |
| Persistent memory | Planned | Save and restore conversation state across sessions, building on the chatbot's existing in-memory history and summarization. |
| Middleware and human approval | Planned | Add checks around agent actions and pause selected tool calls for human review. |
| LangGraph workflows | Planned | Represent agent execution as a stateful graph, with branching, feedback, and iterative refinement loops. |
| Multi-agent systems | Planned | Coordinate agents with distinct responsibilities, task handoffs, and shared results. |

As each milestone is implemented, its code, usage instructions, and design decisions will be documented here.

## Technology stack

| Area | Tools |
| --- | --- |
| Language and environment | Python 3.14+, uv, dotenv |
| LLM access | Groq API through the OpenAI Python SDK |
| Local model inference | Hugging Face Transformers, Sentence Transformers, PyTorch |
| Retrieval pipeline | LangChain document utilities and text splitters, Hugging Face embeddings, Chroma |
| Document parsing and tokenization | pypdf, tiktoken, Hugging Face tokenizers |

Dependencies are declared in [pyproject.toml](pyproject.toml) and locked in [uv.lock](uv.lock).

## Getting started

### 1. Set up the environment

Prerequisites:

- Python 3.14 or later, as declared in the project configuration.
- uv installed and available in your terminal.
- A Groq API key and access to a chat model for the chatbot and RAG demos.
- Internet access for initial model downloads and hosted LLM requests.

From the repository root, install the locked dependencies:

```bash
uv sync --locked
```

### 2. Configure the hosted-model demos

Create a `.env` file in the repository root and replace the placeholder values:

```dotenv
GROK_API_KEY=your_groq_api_key
GROK_OPEN_AI_MODEL=your_groq_chat_model_id
HF_MODEL=your_hugging_face_tokenizer_repository_id
```

The existing variable names use `GROK`, but the code connects to **Groq** at `https://api.groq.com/openai/v1`. Use those variable names exactly as shown. `.env` is excluded by the repository's `.gitignore`.

`HF_MODEL` is used only by the chatbot to load a tokenizer for its input-length check. Choose a tokenizer compatible with your selected chat model; the LLM response itself comes from Groq.

The classification and embedding demos use pretrained models locally and do not require a Groq API key. Their first run downloads the required model files.

### 3. Run a module

Run the scripts from the repository root:

| Demo | Command | Behavior |
| --- | --- | --- |
| Chatbot | `uv run python chat_bot.py` | Opens an interactive conversation and streams responses. |
| Classification | `uv run python sentiment_analysis.py` | Prints ranked topic labels and scores for the sample text. |
| Semantic search | `uv run python embedding.py` | Prints the top two corpus matches as indices and similarity scores. |
| RAG | `uv run python rag.py` | Indexes `symptoms.pdf` into `./chroma/` and opens an interactive question-answering session. |

Type `q` to exit either interactive demo. Edit the sample text, candidate labels, or sentence corpus in the corresponding script to explore different inputs.

The RAG demo currently uses the PDF path, collection name, and domain prompt defined in `rag.py`. To explore another document domain, update those settings together and use a separate collection to keep its retrieval context distinct.

## Repository layout

```text
.
├── chat_bot.py              # Streaming chat and conversation summarization
├── sentiment_analysis.py    # Zero-shot topic classification
├── embedding.py             # Sentence embeddings and semantic search
├── rag.py                   # PDF ingestion, retrieval, and generated answers
├── symptoms.pdf             # Sample document for the RAG demo
├── chroma/                  # Persisted vector-store data
├── src/neon_learn/          # Original package scaffold
├── pyproject.toml           # Project metadata and dependencies
├── uv.lock                  # Dependency lockfile
└── README.md
```

The package metadata still uses `neon-learn`; the demonstrations are launched through the scripts listed above. The package's existing console entry point currently prints a greeting.

## Current scope

This repository contains standalone CLI learning implementations. Automated tests, retrieval benchmarks, and a deployed application are not yet included. Chat history is held in memory for the current session; Chroma persists document embeddings separately.

The chatbot also contains experimental token and cost reporting. Streaming usage depends on the provider response, and summarization requests are not included in its totals, so those figures are not a complete usage ledger.
