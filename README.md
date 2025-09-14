# Multi-Agent AI Research Platform Backend (Stateful Version)

This project is a stateful FastAPI backend for a multi-agent AI system. It orchestrates multiple specialized AI agents for deep research, saves progress for each session, and uses a cloud-based OCR service and a RAG for any supporting document(ppt, doc, txt  files) for ingestion .

## Key Features

-   **Stateful & Persistent**: Each research project is a unique, saved session powered by LangGraph's checkpointer with a SQLite backend.
-   **Isolated Knowledge Base**: Each project has its own private document collection in the vector store, ensuring data privacy between research tasks.
-   **Cloud OCR**: Uses the OpenRouter API for image-to-text conversion, removing local dependencies like Tesseract.
-   **Multi-API Strategy**: Leverages Google Gemini for reasoning and Perplexity for real-time, cited web research.
-   **Real-time & Iterative**: Streams live updates via WebSockets and allows for re-running specific parts of any past research project.

## Setup Instructions

### 1. Prerequisites

-   Python 3.9+

### 2. Clone & Install Dependencies

```bash
# Clone this project
git clone https://github.com/FraanW/Agentic-Research-Tool.git
cd Agentic-Research-Tool

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install Python packages
pip install -r requirements.txt
