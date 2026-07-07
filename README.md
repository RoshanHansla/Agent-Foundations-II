# Agent Foundations II

A follow-on to [Agent-Foundation](https://github.com/RoshanHansla/Agent-Foundation), moving from basic [LangGraph](https://github.com/langchain-ai/langgraph) state graphs into more realistic, LLM-driven agent patterns: tool-calling, stateful tool use, and retrieval-augmented generation (RAG).

| File | Concept |
|---|---|
| [8ReactAgent.py](8ReactAgent.py) | A ReAct-style tool-calling agent. Defines simple tools (`add`, `subtract`, `multiply`, `reverse_words`) with the `@tool` decorator, binds them to `gpt-4o`, and lets the model decide when to call a tool vs. respond directly. The graph loops between the agent node and a `ToolNode` for as long as the model keeps requesting tool calls, then ends once it produces a plain answer. |
| [9Drafter.py](9Drafter.py) | An interactive document-writing assistant ("Drafter"). Keeps the working draft in a module-level variable and exposes `update` (revise the draft) and `save` (write it to a `.txt` file) as tools. Runs an input loop, asking the user what to do next each turn, and ends the graph once a `save` tool call succeeds. |
| [10RAG.py](10RAG.py) | A retrieval-augmented generation agent grounded in a single PDF. Loads and chunks the source PDF with `PyPDFLoader`/`RecursiveCharacterTextSplitter`, embeds the chunks with `text-embedding-3-small`, and stores them in a persisted Chroma vector store. A `retriever_tool` is exposed to the LLM, and a strict system prompt forces every query through that tool — the agent refuses to answer from its own knowledge if the document doesn't cover it. Runs as an interactive Q&A loop until you type `exit`/`quit`. |

## Requirements

All three scripts require `langgraph`, `langchain-openai`, `python-dotenv`, and an `OPENAI_API_KEY` in a local `.env` file. `10RAG.py` additionally requires `langchain-community`, `langchain-text-splitters`, `langchain-chroma`, and a source PDF to index (update `pdf_path` to point at your own document).
