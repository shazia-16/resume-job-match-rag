# Resume–Job Match Assistant (RAG)

A Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **Sentence-Transformers**, **FAISS**, and the **Google Gemini API** that evaluates how well a candidate's resume matches a target job description with grounded, chunk-level evidence.

## How It Works

1. **Chunking & Embeddings:** Splits the uploaded resume into semantic sections/chunks and encodes them using `sentence-transformers` (`all-MiniLM-L6-v2`).
2. **Vector Retrieval:** Indexes resume embeddings in a **FAISS** (`IndexFlatIP` / cosine similarity) vector store and retrieves the top-$k$ most relevant resume chunks for each extracted job requirement.
3. **Grounded LLM Evaluation:** Passes each job requirement alongside only the retrieved resume chunks to **Gemini (`gemini-3.5-flash-lite`)** to classify the requirement as `met`, `partial`, or `missing` with verbatim supporting evidence.

## Retrieval Evaluation

Evaluated with `evaluate.py` across a benchmark set of **20 test questions** over **8 indexed resume chunks** (`sample_resume.txt`):

| Metric | Score |
| :--- | :--- |
| **Hit Rate@1** | **80%** (16 / 20) |
| **Hit Rate@3** | **95%** (19 / 20) |

## Tech Stack

- **Backend API:** Python, FastAPI, Uvicorn
- **Embeddings & Retrieval:** Sentence-Transformers, FAISS (`faiss-cpu`)
- **LLM Integration:** Google GenAI SDK (`gemini-3.5-flash-lite`)

## Setup & Usage

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone [https://github.com/shazia-16/resume-job-match-rag.git](https://github.com/shazia-16/resume-job-match-rag.git)
   cd resume-job-match-rag
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Google AI Studio API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Run the retrieval evaluation:**
   ```bash
   python evaluate.py
   ```

4. **Start the FastAPI server:**
   ```bash
   uvicorn app:app --reload
   ```
   Open `http://127.0.0.1:8000/docs`, expand **`POST /match`**, upload a resume (`.txt`) and a job description (`.txt`), and click **Execute**.