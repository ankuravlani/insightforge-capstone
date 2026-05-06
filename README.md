# InsightForge: AI-Powered Business Intelligence Assistant

An end-to-end Business Intelligence Assistant built as part of the 
Advanced Generative AI Capstone Project.

## Features
- RAG pipeline using LangChain LCEL + FAISS vector store
- OpenAI GPT-4o for natural language business insights
- Multi-turn conversation memory
- 4 domain-knowledge PDFs embedded into knowledge base
- LLM-as-judge model evaluation
- 6 interactive Plotly visualizations
- 4-page Streamlit UI (Dashboard, AI Assistant, Visualizations, Data Explorer)

## Tech Stack
- Python, LangChain, LangChain-Core (LCEL)
- OpenAI GPT-4o + text-embedding-3-small
- FAISS Vector Store
- Pandas, Plotly, Streamlit, PyPDF

## Project Structure
insightforge_capstone.ipynb  → Main notebook (Part 1 + Part 2)
app.py                       → Streamlit UI
requirements.txt             → Dependencies
sales_data.csv               → Sales dataset (2500 records)

## How to Run
pip install -r requirements.txt
streamlit run app.py
