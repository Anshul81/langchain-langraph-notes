# LangChain, RAG, and MCP - Comprehensive Interview Guide

## Table of Contents
1. [LangChain](#langchain)
2. [RAG (Retrieval-Augmented Generation)](#rag-retrieval-augmented-generation)
3. [MCP (Model Context Protocol)](#mcp-model-context-protocol)
4. [Integration Patterns](#integration-patterns)
5. [Interview Questions](#interview-questions)

---

# LangChain

## What is LangChain?

**LangChain** is an open-source framework for building applications powered by Large Language Models (LLMs). It provides abstractions and tools to:
- Connect LLMs with external data sources
- Chain multiple LLM calls together
- Build agents that can use tools
- Manage prompts and memory
- Create complex AI workflows

**Key Benefits:**
- Modular components (mix and match)
- Provider-agnostic (works with OpenAI, Anthropic, Google, etc.)
- Production-ready patterns
- Rich ecosystem of integrations
- Active community

**Use Cases:**
- Chatbots and conversational AI
- Document Q&A systems
- Code generation and analysis
- Data analysis agents
- Automated research assistants
- Content generation pipelines

## Core Components

### 1. Models (LLMs)

LangChain supports multiple LLM providers:

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

# OpenAI
llm = ChatOpenAI(model="gpt-4", temperature=0.7)

# Anthropic Claude
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")

# Google Gemini
llm = ChatGoogleGenerativeAI(model="gemini-pro")

# Groq
llm = ChatGroq(model="llama3-70b-8192")

# Simple invocation
response = llm.invoke("What is LangChain?")
print(response.content)
```

### 2. Prompts

**Prompt Templates** - Reusable prompt structures:

```python
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.prompts import HumanMessagePromptTemplate, SystemMessagePromptTemplate

# Simple template
template = PromptTemplate(
    input_variables=["product"],
    template="Write a tagline for a product: {product}"
)

prompt = template.format(product="AI-powered notebook")
print(prompt)

# Chat template
chat_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "You are a helpful assistant that translates {input_language} to {output_language}."
    ),
    HumanMessagePromptTemplate.from_template("{text}")
])

messages = chat_template.format_messages(
    input_language="English",
    output_language="Spanish",
    text="Hello, how are you?"
)

# Few-shot prompts
from langchain.prompts import FewShotPromptTemplate

examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
]

example_template = PromptTemplate(
    input_variables=["input", "output"],
    template="Input: {input}\nOutput: {output}"
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_template,
    prefix="Give the antonym of the word:",
    suffix="Input: {adjective}\nOutput:",
    input_variables=["adjective"]
)

print(few_shot_prompt.format(adjective="big"))
```

### 3. Chains

**Chains** connect components in sequences:

```python
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

# Simple chain
llm = ChatOpenAI(temperature=0.7)
prompt = PromptTemplate(
    input_variables=["product"],
    template="What is a good name for a company that makes {product}?"
)

chain = LLMChain(llm=llm, prompt=prompt)
result = chain.run("eco-friendly water bottles")
print(result)

# Sequential chain
from langchain.chains import SimpleSequentialChain

# Chain 1: Generate company name
chain_one = LLMChain(
    llm=llm,
    prompt=PromptTemplate(
        input_variables=["product"],
        template="What is a good name for a company that makes {product}?"
    )
)

# Chain 2: Generate tagline
chain_two = LLMChain(
    llm=llm,
    prompt=PromptTemplate(
        input_variables=["company_name"],
        template="Write a catchy tagline for the following company: {company_name}"
    )
)

overall_chain = SimpleSequentialChain(
    chains=[chain_one, chain_two],
    verbose=True
)

tagline = overall_chain.run("eco-friendly water bottles")
print(tagline)
```

**Modern Approach: LCEL (LangChain Expression Language)**

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser

# LCEL uses pipe operator |
llm = ChatOpenAI()
prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
output_parser = StrOutputParser()

# Chain with pipe operator
chain = prompt | llm | output_parser

# Invoke
result = chain.invoke({"topic": "programming"})
print(result)

# Streaming
for chunk in chain.stream({"topic": "AI"}):
    print(chunk, end="", flush=True)

# Batch processing
results = chain.batch([
    {"topic": "cats"},
    {"topic": "dogs"},
    {"topic": "birds"}
])
```

### 4. Memory

**Memory** allows conversations to maintain context:

```python
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain.chains import ConversationChain
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)

# Buffer memory (stores all messages)
memory = ConversationBufferMemory()
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

conversation.predict(input="Hi, I'm Alice")
conversation.predict(input="What's my name?")
# Output: "Your name is Alice"

# View memory
print(memory.load_memory_variables({}))

# Summary memory (summarizes old messages)
summary_memory = ConversationSummaryMemory(llm=llm)
conversation_with_summary = ConversationChain(
    llm=llm,
    memory=summary_memory,
    verbose=True
)

# Window memory (keeps last k messages)
from langchain.memory import ConversationBufferWindowMemory

window_memory = ConversationBufferWindowMemory(k=3)  # keep last 3 exchanges

# Entity memory (tracks entities mentioned)
from langchain.memory import ConversationEntityMemory

entity_memory = ConversationEntityMemory(llm=llm)
```

### 5. Agents & Tools

**Agents** can decide which tools to use:

```python
from langchain.agents import initialize_agent, Tool, AgentType
from langchain_openai import ChatOpenAI
from langchain.tools import tool

# Define tools
@tool
def get_weather(location: str) -> str:
    """Get the current weather for a location"""
    # In production, call real weather API
    return f"The weather in {location} is sunny, 72°F"

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression"""
    try:
        result = eval(expression)  # Use safe eval in production!
        return f"Result: {result}"
    except:
        return "Error calculating expression"

@tool
def search_database(query: str) -> str:
    """Search the knowledge database"""
    # Simulate database search
    return f"Found 3 results for '{query}'"

# Create agent with tools
llm = ChatOpenAI(temperature=0)
tools = [get_weather, calculate, search_database]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# Agent decides which tool to use
result = agent.run("What's the weather in New York? Also, what's 15 * 24?")
print(result)

# Modern approach: Using create_react_agent
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

# Pull prompt from LangChain Hub
prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = agent_executor.invoke({"input": "What's 15 * 24?"})
```

### 6. Document Loaders

Load data from various sources:

```python
from langchain.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    UnstructuredHTMLLoader,
    DirectoryLoader
)

# Text file
loader = TextLoader("document.txt")
documents = loader.load()

# PDF
pdf_loader = PyPDFLoader("paper.pdf")
pages = pdf_loader.load_and_split()

# CSV
csv_loader = CSVLoader("data.csv")
data = csv_loader.load()

# Directory (all .txt files)
dir_loader = DirectoryLoader("./docs", glob="**/*.txt", loader_cls=TextLoader)
docs = dir_loader.load()

# Web pages
from langchain.document_loaders import WebBaseLoader

web_loader = WebBaseLoader("https://example.com")
web_docs = web_loader.load()

# Each document has content and metadata
print(documents[0].page_content)
print(documents[0].metadata)
```

### 7. Text Splitters

Split large documents into chunks:

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter
)

# Recursive splitter (most common)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

texts = text_splitter.split_text(long_document)

# Split documents
docs = text_splitter.split_documents(documents)

# Token-based splitter
token_splitter = TokenTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)

# Code splitter
from langchain.text_splitter import Language, RecursiveCharacterTextSplitter

python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=100
)

code_chunks = python_splitter.split_text(python_code)
```

### 8. Output Parsers

Structure LLM outputs:

```python
from langchain.output_parsers import PydanticOutputParser, StructuredOutputParser
from langchain.prompts import PromptTemplate
from pydantic import BaseModel, Field

# Pydantic parser
class Person(BaseModel):
    name: str = Field(description="Person's name")
    age: int = Field(description="Person's age")
    occupation: str = Field(description="Person's job")

parser = PydanticOutputParser(pydantic_object=Person)

prompt = PromptTemplate(
    template="Extract information about the person.\n{format_instructions}\n{query}",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser

result = chain.invoke({
    "query": "John is a 35 year old software engineer"
})
print(type(result))  # <class 'Person'>
print(result.name)   # John
print(result.age)    # 35

# Structured output parser
from langchain.output_parsers import ResponseSchema

response_schemas = [
    ResponseSchema(name="answer", description="answer to the user's question"),
    ResponseSchema(name="confidence", description="confidence level 0-100"),
    ResponseSchema(name="source", description="source of information")
]

structured_parser = StructuredOutputParser.from_response_schemas(response_schemas)

format_instructions = structured_parser.get_format_instructions()
```

---

# RAG (Retrieval-Augmented Generation)

## What is RAG?

**RAG** is a technique that enhances LLM responses by:
1. **Retrieving** relevant information from external knowledge sources
2. **Augmenting** the prompt with retrieved context
3. **Generating** a response using both the LLM's knowledge and retrieved data

**Why RAG?**
- LLMs have limited context windows
- LLMs' knowledge has a cutoff date
- Reduces hallucinations
- Provides up-to-date information
- Enables private/domain-specific knowledge
- More cost-effective than fine-tuning

**RAG vs Fine-tuning:**
- RAG: Dynamic, up-to-date, no training needed
- Fine-tuning: Static knowledge, expensive, requires training data

## RAG Architecture

```
User Query
    ↓
[1. Query Processing]
    ↓
[2. Retrieval - Search Vector DB]
    ↓
[3. Context Retrieved]
    ↓
[4. Prompt Augmentation]
    ↓
[5. LLM Generation]
    ↓
Response
```

## Key Components

### 1. Embeddings

Convert text to vectors:

```python
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

# OpenAI embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Google embeddings
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# HuggingFace (local, free)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Generate embedding
text = "LangChain is a framework for LLM applications"
vector = embeddings.embed_query(text)
print(len(vector))  # e.g., 384 dimensions

# Batch embeddings
texts = ["First document", "Second document", "Third document"]
vectors = embeddings.embed_documents(texts)
```

### 2. Vector Stores

Store and search embeddings:

```python
from langchain_community.vectorstores import FAISS, Chroma, Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

embeddings = OpenAIEmbeddings()

# FAISS (local, in-memory)
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_texts(
    texts=["Document 1 content", "Document 2 content"],
    embedding=embeddings
)

# Save/load
vectorstore.save_local("faiss_index")
loaded_vectorstore = FAISS.load_local("faiss_index", embeddings)

# Chroma (local, persistent)
from langchain_community.vectorstores import Chroma

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Pinecone (cloud, production)
from langchain_community.vectorstores import Pinecone
import pinecone

pinecone.init(api_key="your-api-key", environment="us-west1-gcp")

vectorstore = Pinecone.from_documents(
    documents=docs,
    embedding=embeddings,
    index_name="langchain-index"
)

# Similarity search
query = "What is LangChain?"
docs = vectorstore.similarity_search(query, k=3)

# Search with scores
docs_with_scores = vectorstore.similarity_search_with_score(query, k=3)
for doc, score in docs_with_scores:
    print(f"Score: {score}")
    print(doc.page_content)

# MMR (Maximal Marginal Relevance) - diverse results
docs = vectorstore.max_marginal_relevance_search(query, k=3, fetch_k=10)
```

### 3. Retrievers

Interface for fetching relevant documents:

```python
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(texts, embeddings)

# Basic retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
docs = retriever.get_relevant_documents("What is RAG?")

# Retriever with search type
retriever = vectorstore.as_retriever(
    search_type="mmr",  # or "similarity", "similarity_score_threshold"
    search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5}
)

# Score threshold retriever
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.8, "k": 5}
)

# Contextual compression retriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

llm = ChatOpenAI(temperature=0)
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)

compressed_docs = compression_retriever.get_relevant_documents("What is RAG?")

# Multi-query retriever
from langchain.retrievers.multi_query import MultiQueryRetriever

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)
# Generates multiple query variations for better retrieval
docs = multi_query_retriever.get_relevant_documents("Tell me about RAG")
```

## Complete RAG Implementation

### Basic RAG

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader

# 1. Load documents
loader = TextLoader("knowledge_base.txt")
documents = loader.load()

# 2. Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
texts = text_splitter.split_documents(documents)

# 3. Create embeddings and vector store
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(texts, embeddings)

# 4. Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 5. Create QA chain
llm = ChatOpenAI(temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",  # "stuff", "map_reduce", "refine", "map_rerank"
    retriever=retriever,
    return_source_documents=True
)

# 6. Query
query = "What is LangChain used for?"
result = qa_chain({"query": query})

print(result["result"])
print("\nSources:")
for doc in result["source_documents"]:
    print(f"- {doc.metadata}")
```

### Advanced RAG with LCEL

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# Setup
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(texts, embeddings)
retriever = vectorstore.as_retriever()

# Custom prompt
template = """Answer the question based only on the following context:

{context}

Question: {question}

Answer: """

prompt = ChatPromptTemplate.from_template(template)
llm = ChatOpenAI(temperature=0)

# RAG chain with LCEL
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Query
answer = rag_chain.invoke("What is LangChain?")
print(answer)

# With source tracking
from operator import itemgetter

rag_chain_with_source = {
    "context": itemgetter("question") | retriever | format_docs,
    "question": itemgetter("question")
} | prompt | llm | StrOutputParser()

result = rag_chain_with_source.invoke({"question": "What is RAG?"})
```

### Conversational RAG

```python
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Memory to track conversation
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

# Conversational chain
conversation_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

# Multi-turn conversation
result1 = conversation_chain({"question": "What is LangChain?"})
print(result1["answer"])

result2 = conversation_chain({"question": "What are its main components?"})
print(result2["answer"])  # Uses context from previous question

result3 = conversation_chain({"question": "Can you give me an example?"})
print(result3["answer"])  # Maintains full conversation context
```

## Advanced RAG Techniques

### 1. Hybrid Search (Dense + Sparse)

```python
from langchain.retrievers import BM25Retriever, EnsembleRetriever

# BM25 (keyword-based, sparse)
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

# FAISS (semantic, dense)
faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Ensemble (combine both)
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.4, 0.6]  # 40% BM25, 60% semantic
)

docs = ensemble_retriever.get_relevant_documents("What is RAG?")
```

### 2. Query Transformation

```python
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# Step-back prompting
step_back_template = """You are an expert at world knowledge.
Your task is to step back and paraphrase a question to a more generic step-back question.

Original question: {question}
Step-back question:"""

step_back_chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate(template=step_back_template, input_variables=["question"])
)

original_q = "How did Apple's revenue change in Q3 2023?"
step_back_q = step_back_chain.run(question=original_q)
# Might produce: "What factors influence a company's quarterly revenue?"

# Then retrieve using both questions
```

### 3. Re-ranking

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CohereRerank

# Cohere re-ranker
compressor = CohereRerank(cohere_api_key="your-key", top_n=3)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)

# First retrieves top-k, then re-ranks to top-n
docs = compression_retriever.get_relevant_documents(query)
```

### 4. Parent Document Retriever

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

# Store for parent documents
store = InMemoryStore()

# Small chunks for retrieval, large chunks for context
parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=200),
    parent_splitter=RecursiveCharacterTextSplitter(chunk_size=1000)
)

parent_retriever.add_documents(documents)

# Retrieves small chunks but returns parent context
docs = parent_retriever.get_relevant_documents(query)
```

## RAG Evaluation

```python
from langchain.evaluation import load_evaluator

# Relevance evaluation
relevance_evaluator = load_evaluator("criteria", criteria="relevance")

eval_result = relevance_evaluator.evaluate_strings(
    prediction="LangChain is a framework for building LLM applications",
    input="What is LangChain?",
    reference="LangChain is a framework for developing applications powered by language models"
)

print(eval_result)

# Custom metrics
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision
)

# Evaluate RAG system
evaluation_result = evaluate(
    dataset=test_dataset,
    metrics=[faithfulness, answer_relevancy, context_recall, context_precision]
)
```

---

# MCP (Model Context Protocol)

## What is MCP?

**Model Context Protocol (MCP)** is an open protocol by Anthropic that provides a standardized way to connect AI assistants (like Claude) to external data sources and tools.

**Key Concepts:**
- **Protocol**, not a framework - defines how to connect resources
- **Client-Server Architecture** - AI is client, data sources are servers
- **Standardized Interface** - Works across different AI systems
- **Local-first** - Servers run on user's machine for privacy

**Why MCP?**
- Eliminates custom integrations for each data source
- One implementation works across all MCP clients
- Secure, local data access
- Composable - mix multiple MCP servers
- Open standard

## MCP Architecture

```
┌─────────────────┐
│   AI Assistant  │  (Claude, other LLMs)
│    (Client)     │
└────────┬────────┘
         │ MCP Protocol
         │
    ┌────┴────────────────────┬────────────────┐
    │                         │                │
┌───▼─────┐           ┌───────▼──┐    ┌───────▼──┐
│  MCP    │           │   MCP    │    │   MCP    │
│ Server  │           │  Server  │    │  Server  │
│(Postgres│           │ (GitHub) │    │(Filesystem)
└─────────┘           └──────────┘    └──────────┘
     │                     │                │
     │                     │                │
┌────▼─────┐         ┌────▼──────┐   ┌────▼─────┐
│ Database │         │   GitHub  │   │   Files  │
└──────────┘         └───────────┘   └──────────┘
```

## MCP Components

### 1. Resources

**Resources** are data that AI can read:
- Files, database records, API responses
- Read-only by default
- Identified by URIs

### 2. Tools

**Tools** are functions AI can execute:
- Database queries, API calls, file operations
- Can modify state
- Defined with JSON Schema

### 3. Prompts

**Prompts** are reusable templates:
- Pre-defined workflows
- Can include context from resources
- Shareable across sessions

## MCP Server Example (Python)

```python
from mcp.server import Server, Resource, Tool
from mcp.server.stdio import stdio_server
from typing import Any
import sqlite3

# Create MCP server
app = Server("my-database-server")

# Define a resource (read data)
@app.resource("database://users")
async def get_users() -> Resource:
    """Get list of users from database"""
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email FROM users")
    users = cursor.fetchall()
    conn.close()

    return Resource(
        uri="database://users",
        mimeType="application/json",
        text=str(users)
    )

# Define a tool (execute action)
@app.tool()
async def search_users(query: str) -> str:
    """Search users by name or email"""
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, email FROM users WHERE name LIKE ? OR email LIKE ?",
        (f"%{query}%", f"%{query}%")
    )
    results = cursor.fetchall()
    conn.close()

    return f"Found {len(results)} users: {results}"

@app.tool()
async def create_user(name: str, email: str) -> str:
    """Create a new user"""
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO users (name, email) VALUES (?, ?)",
        (name, email)
    )
    conn.commit()
    user_id = cursor.lastrowid
    conn.close()

    return f"Created user {name} with ID {user_id}"

# Run server
if __name__ == "__main__":
    import asyncio
    asyncio.run(stdio_server(app))
```

## MCP Client (Using with LangChain)

```python
import anthropic
from anthropic import Anthropic

client = Anthropic(api_key="your-api-key")

# MCP tools are automatically available to Claude
response = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=1024,
    tools=[
        {
            "name": "search_users",
            "description": "Search users by name or email",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    }
                },
                "required": ["query"]
            }
        }
    ],
    messages=[
        {"role": "user", "content": "Find users with email containing 'gmail'"}
    ]
)

# Claude will use the tool if appropriate
if response.stop_reason == "tool_use":
    tool_use = next(block for block in response.content if block.type == "tool_use")
    print(f"Tool used: {tool_use.name}")
    print(f"Arguments: {tool_use.input}")
```

## MCP + LangChain Integration

```python
from langchain.tools import StructuredTool
from langchain.agents import initialize_agent, AgentType
from langchain_anthropic import ChatAnthropic

# Wrap MCP tools as LangChain tools
def mcp_search_users(query: str) -> str:
    """Search users via MCP server"""
    # Call MCP server (over stdio or HTTP)
    # This is simplified - actual implementation uses MCP protocol
    return "User search results"

search_tool = StructuredTool.from_function(
    func=mcp_search_users,
    name="search_users",
    description="Search for users by name or email"
)

# Create agent with MCP tools
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")
tools = [search_tool]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# Agent can now use MCP tools
result = agent.run("Find all users with gmail addresses")
```

## Popular MCP Servers

### 1. Filesystem MCP Server
```bash
# Install
npm install -g @modelcontextprotocol/server-filesystem

# Run
mcp-server-filesystem /path/to/directory
```

Access files, search, read/write operations.

### 2. PostgreSQL MCP Server
```bash
npm install -g @modelcontextprotocol/server-postgres
mcp-server-postgres postgresql://user:pass@localhost/db
```

Query databases, execute SQL, retrieve schemas.

### 3. GitHub MCP Server
```bash
npm install -g @modelcontextprotocol/server-github
mcp-server-github --token YOUR_GITHUB_TOKEN
```

Search repos, read files, create issues/PRs.

### 4. Web Search MCP Server
```bash
npm install -g @modelcontextprotocol/server-brave-search
mcp-server-brave-search --api-key YOUR_API_KEY
```

Web search results for AI.

## Building Custom MCP Server

```python
# mcp_weather_server.py
from mcp.server import Server
from mcp.server.stdio import stdio_server
import requests

app = Server("weather-server")

@app.tool()
async def get_weather(city: str) -> str:
    """Get current weather for a city"""
    # Call weather API
    response = requests.get(
        f"https://api.openweathermap.org/data/2.5/weather",
        params={"q": city, "appid": "YOUR_API_KEY", "units": "metric"}
    )
    data = response.json()

    temp = data["main"]["temp"]
    description = data["weather"][0]["description"]

    return f"Weather in {city}: {description}, {temp}°C"

@app.tool()
async def get_forecast(city: str, days: int = 3) -> str:
    """Get weather forecast for a city"""
    # Call forecast API
    response = requests.get(
        f"https://api.openweathermap.org/data/2.5/forecast",
        params={"q": city, "appid": "YOUR_API_KEY", "units": "metric", "cnt": days * 8}
    )
    data = response.json()

    forecast = []
    for item in data["list"]:
        forecast.append(f"{item['dt_txt']}: {item['weather'][0]['description']}, {item['main']['temp']}°C")

    return "\n".join(forecast)

@app.resource("weather://cities")
async def list_cities():
    """List available cities"""
    cities = ["New York", "London", "Tokyo", "Paris", "Sydney"]
    return {"uri": "weather://cities", "text": ", ".join(cities)}

if __name__ == "__main__":
    import asyncio
    asyncio.run(stdio_server(app))
```

**Run the server:**
```bash
python mcp_weather_server.py
```

**Configure in Claude Desktop** (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "weather": {
      "command": "python",
      "args": ["/path/to/mcp_weather_server.py"]
    }
  }
}
```

## MCP vs Traditional APIs

| Feature | Traditional API | MCP |
|---------|----------------|-----|
| Integration | Custom per app | Standardized protocol |
| Discovery | Manual docs | Auto-discovery |
| Security | API keys, OAuth | Local-first, stdio |
| Composability | Limited | High (mix servers) |
| AI-native | No | Yes |

---

# Integration Patterns

## LangChain + RAG

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load knowledge base
loader = DirectoryLoader("./docs", glob="**/*.md")
documents = loader.load()

# Split and embed
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = splitter.split_documents(documents)

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(texts, embeddings)

# RAG chain
llm = ChatOpenAI(temperature=0)
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

result = qa({"query": "How do I install LangChain?"})
print(result["result"])
```

## LangChain + MCP

```python
from langchain.tools import tool
from langchain.agents import initialize_agent
from langchain_anthropic import ChatAnthropic

# Define MCP tools as LangChain tools
@tool
def query_database(sql: str) -> str:
    """Execute SQL query via MCP database server"""
    # Call MCP server
    return "Query results"

@tool
def search_files(pattern: str) -> str:
    """Search files via MCP filesystem server"""
    # Call MCP server
    return "File search results"

# Create agent
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")
tools = [query_database, search_files]

agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)
result = agent.run("Find all users in the database who signed up last week")
```

## RAG + MCP

```python
# MCP server provides real-time data
# RAG provides semantic search over documents
# Combined: best of both worlds

from langchain.agents import Tool

# RAG tool
def rag_search(query: str) -> str:
    """Search documentation using RAG"""
    return qa_chain({"query": query})["result"]

# MCP tools
def get_live_data(resource: str) -> str:
    """Get live data from MCP server"""
    # Call MCP server
    return "Live data"

rag_tool = Tool(name="search_docs", func=rag_search, description="Search documentation")
mcp_tool = Tool(name="get_data", func=get_live_data, description="Get live data")

# Agent decides when to use each
agent = initialize_agent([rag_tool, mcp_tool], llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)
result = agent.run("What's the current stock price and what does our documentation say about trading strategies?")
```

## Complete Production Example

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pinecone

class ProductionRAGSystem:
    def __init__(self):
        # Initialize LLM
        self.llm = ChatOpenAI(temperature=0, model="gpt-4")
        self.embeddings = OpenAIEmbeddings()

        # Initialize vector store
        pinecone.init(api_key="your-key", environment="us-west1-gcp")
        self.vectorstore = Pinecone.from_existing_index("docs-index", self.embeddings)

        # Memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        # RAG chain
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 5}),
            memory=self.memory,
            return_source_documents=True
        )

    def setup_mcp_tools(self):
        """Setup MCP tools"""
        @tool
        def query_analytics(metric: str) -> str:
            """Get analytics data via MCP"""
            # Call MCP analytics server
            return f"Analytics for {metric}"

        @tool
        def get_user_data(user_id: str) -> str:
            """Get user data via MCP"""
            # Call MCP database server
            return f"User data for {user_id}"

        return [query_analytics, get_user_data]

    def create_agent(self):
        """Create agent with RAG and MCP tools"""
        # RAG as a tool
        rag_tool = Tool(
            name="search_documentation",
            func=lambda q: self.qa_chain({"question": q})["answer"],
            description="Search company documentation and knowledge base"
        )

        # Combine with MCP tools
        all_tools = [rag_tool] + self.setup_mcp_tools()

        # Create agent
        agent = initialize_agent(
            tools=all_tools,
            llm=self.llm,
            agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
            memory=self.memory,
            verbose=True
        )

        return agent

    def query(self, question: str):
        """Query the system"""
        agent = self.create_agent()
        result = agent.run(question)
        return result

# Usage
system = ProductionRAGSystem()

# Combines RAG search + MCP data access + conversational memory
response = system.query(
    "What does our documentation say about API rate limits, "
    "and what are the current usage stats for user123?"
)
print(response)
```

---

# Interview Questions

## LangChain Questions

**Q: What is LangChain and why use it?**
- Framework for building LLM applications
- Provides modular components (models, prompts, chains, agents)
- Abstracts away provider differences
- Handles common patterns (memory, RAG, agents)
- Production-ready with monitoring and debugging

**Q: Explain the difference between Chains and Agents**
- **Chains**: Predefined sequence of operations, deterministic
- **Agents**: Dynamic decision-making, chooses tools based on input
- Chains: faster, predictable, good for known workflows
- Agents: flexible, can handle varied inputs, more expensive

**Q: What is LCEL?**
- LangChain Expression Language
- Modern way to build chains using pipe operator (|)
- More Pythonic, easier to read
- Supports streaming, batching, async out of the box
- Example: `chain = prompt | llm | parser`

**Q: How does memory work in LangChain?**
- Stores conversation history
- Types: Buffer (all messages), Window (last k), Summary (summarized)
- Injected into prompts automatically
- Can be backed by different stores (memory, Redis, DB)

**Q: What are the different chain types in RetrievalQA?**
- **stuff**: Put all docs in single prompt (simplest, limited by context)
- **map_reduce**: Process each doc separately, then combine (scales well)
- **refine**: Iteratively refine answer with each doc
- **map_rerank**: Score each answer, return highest score

## RAG Questions

**Q: What is RAG and why use it?**
- Retrieval-Augmented Generation
- Combines LLM with external knowledge retrieval
- Reduces hallucinations, provides sources, up-to-date info
- More cost-effective than fine-tuning
- Dynamic knowledge updates

**Q: Explain the RAG pipeline**
1. Index: Document → Chunks → Embeddings → Vector Store
2. Retrieve: Query → Embedding → Similarity Search → Relevant Docs
3. Generate: Query + Context → LLM → Answer

**Q: What are embeddings?**
- Vector representations of text
- Similar meaning = similar vectors
- Enable semantic search (not just keywords)
- Typically 384-1536 dimensions
- Models: OpenAI, Sentence Transformers, Cohere

**Q: How do you handle large documents?**
- Split into chunks with overlap
- Use RecursiveCharacterTextSplitter
- Chunk size balances context vs. precision
- Overlap prevents information loss at boundaries
- Parent Document Retriever: small chunks for search, large for context

**Q: What is the difference between semantic and keyword search?**
- **Semantic**: Understands meaning, finds related concepts, uses embeddings
- **Keyword** (BM25): Exact/partial matches, traditional search
- Hybrid: Combine both for best results

**Q: How do you evaluate RAG systems?**
- **Faithfulness**: Answer grounded in context?
- **Answer Relevancy**: Answers the question?
- **Context Precision**: Retrieved docs relevant?
- **Context Recall**: All needed info retrieved?
- Tools: RAGAS, LangSmith, human evaluation

**Q: What are advanced RAG techniques?**
- **Hybrid search**: Dense + sparse retrieval
- **Re-ranking**: LLM re-ranks retrieved docs
- **Query transformation**: Rephrase query for better retrieval
- **Multi-query**: Generate multiple query variations
- **HyDE**: Generate hypothetical answer, search with that

## MCP Questions

**Q: What is MCP?**
- Model Context Protocol by Anthropic
- Open standard for connecting AI to data sources
- Client-server architecture (AI = client, data = server)
- Local-first, secure, composable

**Q: How is MCP different from function calling?**
- **MCP**: Standardized protocol, works across AI systems, discoverable
- **Function calling**: Custom per application, manual integration
- MCP enables one implementation for all MCP clients

**Q: What are MCP resources vs tools?**
- **Resources**: Read-only data (files, DB records, API responses)
- **Tools**: Actions that can modify state (write file, run query)
- Both are exposed through standardized protocol

**Q: How do you build an MCP server?**
```python
from mcp.server import Server
app = Server("my-server")

@app.resource("uri://resource")
async def get_data():
    return {"uri": "...", "text": "data"}

@app.tool()
async def do_action(param: str) -> str:
    return "result"
```

**Q: How does MCP improve security?**
- Local-first: servers run on user's machine
- No API keys sent to cloud
- User controls data access
- stdio communication (no network required)

## Combined Questions

**Q: How would you build a production RAG system?**
1. Document ingestion pipeline (loaders, splitters)
2. Embedding generation (batch processing)
3. Vector store (Pinecone, Weaviate for production)
4. Retrieval strategy (hybrid search, re-ranking)
5. LLM generation with prompt engineering
6. Evaluation metrics and monitoring
7. Caching and optimization
8. User feedback loop

**Q: LangChain vs LlamaIndex?**
- **LangChain**: General-purpose, agents, chains, broader ecosystem
- **LlamaIndex**: Specialized for RAG and data indexing
- LangChain: more flexible, more complex
- LlamaIndex: simpler for pure RAG use cases

**Q: How do you handle rate limits with LLMs?**
- Batching requests
- Caching responses
- Exponential backoff retry
- Use smaller models when possible
- LangChain's RateLimitingChain

**Q: What's the difference between vector search and graph search?**
- **Vector**: Semantic similarity, good for unstructured text
- **Graph**: Relationship-based, good for structured data
- Can combine: Neo4j vector index for semantic graph search

**Q: How would you implement access control in RAG?**
- Filter documents at retrieval time based on user permissions
- Metadata filtering in vector search
- MCP servers can enforce access control
- Example: `retriever.search_kwargs = {"filter": {"user_id": user_id}}`

**Q: Describe a real-world project using LangChain + RAG**
- **Customer support chatbot**:
  - RAG: Search help docs, FAQs, past tickets
  - Tools: Check order status (MCP), create ticket
  - Memory: Maintain conversation context
  - Agent: Decide when to search vs. use tools
  - Evaluation: Track answer quality, user satisfaction

## Best Practices

1. **Prompt Engineering**: Clear, specific prompts with examples
2. **Chunk Size**: Balance granularity and context (500-1000 tokens)
3. **Retrieval**: Use hybrid search + re-ranking for best results
4. **Evaluation**: Continuous monitoring with metrics
5. **Caching**: Cache embeddings and LLM responses
6. **Error Handling**: Graceful fallbacks for API failures
7. **Monitoring**: Log queries, latencies, costs
8. **Security**: Validate inputs, sanitize outputs, control access

---

## Resources

**LangChain:**
- Docs: https://python.langchain.com/
- GitHub: https://github.com/langchain-ai/langchain
- LangSmith (observability): https://smith.langchain.com/

**RAG:**
- RAGAS (evaluation): https://github.com/explodinggradients/ragas
- LlamaIndex: https://www.llamaindex.ai/
- Vector DBs: Pinecone, Weaviate, Qdrant, Chroma

**MCP:**
- Docs: https://modelcontextprotocol.io/
- Spec: https://spec.modelcontextprotocol.io/
- Servers: https://github.com/modelcontextprotocol/servers

Good luck with your interview! 🚀
