# The Intelligence Digest 
The Intelligence Digest is an end-to-end agentic system that automatically gathers, processes, and summarizes the latest developments in artificial intelligence. It combines real-time data ingestion, retrieval-augmented generation (RAG), and evaluation-driven workflows to deliver concise, structured, and interview-ready insights.

# Overview
The AI landscape evolves rapidly, making it difficult to stay updated with relevant tools, models, and trends. This project solves that problem by building an intelligent pipeline that:

- Fetches real-time AI news from trusted sources
- Extracts and structures article content
- Retrieves relevant information using semantic search
- Generates high-quality summaries
- Evaluates outputs for reliability and completeness

# System Workflow

The system follows a structured agentic pipeline:

1. Live Ingestion
- Collects AI-related articles using RSS feeds and extracts full content.
2. Processing & Indexing
- Cleans and structures articles
- Splits content into chunks
- Generates embeddings
- Stores vectors using FAISS
3. Query Understanding (Planner)
- Interprets user intent and refines the search query.
4. Retrieval (RAG)
- Finds the most relevant content using vector similarity search.
5. Generation (Digest Creation)
Produces a structured output including:
- Top updates
- TL;DR summary
- Why it matters
- Interview-ready insights
6. Evaluation & Guardrails
- Validates output format
- Scores quality using an LLM judge
- Applies retry logic if needed

# Example Queries
1. “Give me the latest AI tools and agents for interviews”
2. “What are recent enterprise AI trends?”
3. “Summarize this week’s AI updates”

# Observations
- The system simplifies staying updated with AI by consolidating real-time information into a structured, easy-to-read digest.
- Real-time ingestion improves relevance, making the output more useful compared to static summaries.
- Structured outputs (Top Updates, TL;DR, Takeaways) make the information more practical, especially for quick understanding and interviews.
- Not all retrieved content is equally useful, highlighting the importance of filtering and summarization.
- The evaluation and validation layers help maintain consistency and reliability in the generated output.

# Tech Stack
- Python
- Streamlit
- OpenAI API (LLMs + embeddings)
- FAISS (vector database)
- BeautifulSoup / newspaper3k (web scraping)
- RSS feeds (live data ingestion)
