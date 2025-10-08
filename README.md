<div id="top">

<div align="center">

# 💼 CVINSIGHT

<em>AI-Powered CV Understanding & Job Matching Chatbot</em>  
Your personal career assistant powered by BERT + GPT + LangChain.

<img src="https://img.shields.io/github/last-commit/Semih-Kocadere/CVInsight?style=flat&logo=git&logoColor=white&color=0080ff">
<img src="https://img.shields.io/github/languages/top/Semih-Kocadere/CVInsight?style=flat&color=0080ff">
<img src="https://img.shields.io/github/languages/count/Semih-Kocadere/CVInsight?style=flat&color=0080ff">

<em>Built with:</em>  
<img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=Python&logoColor=white">
<img src="https://img.shields.io/badge/FastAPI-009688.svg?style=flat&logo=FastAPI&logoColor=white">
<img src="https://img.shields.io/badge/LangChain-121212.svg?style=flat&logo=LangChain&logoColor=white">
<img src="https://img.shields.io/badge/OpenAI-412991.svg?style=flat&logo=OpenAI&logoColor=white">
<img src="https://img.shields.io/badge/FAISS-00599C.svg?style=flat&logo=Meta&logoColor=white">
<img src="https://img.shields.io/badge/SerpAPI-00C851.svg?style=flat&logo=Google&logoColor=white">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B.svg?style=flat&logo=Streamlit&logoColor=white">

    
🚀 **[Try the Live Demo on UcanBeHub](https://ucanblehub.com/your-project-link)**  
  *The demo is live, but some features of the site are still under development.*
</div>

---

## 🧠 Overview

**CVInsight** is an **AI-powered career assistant** that understands your CV, detects when you share a job posting, and automatically evaluates how well you fit that role.  
It combines **BERT-based semantic matching** with **GPT’s reasoning** — enabling natural, conversational interactions and insightful fit analysis. 

Just **upload your CV once** and **chat naturally** — the agent handles everything else.

---

## 🚀 Key Capabilities

| Feature | Description |
|----------|-------------|
| 📤 **CV Upload** | Upload a PDF CV once — it’s parsed, structured, and embedded for semantic retrieval. |
| 💬 **Chat-based Interaction** | Talk naturally with your career assistant (LangChain + GPT). |
| 🧠 **Job Detection** | If you paste a job ad, the system automatically recognizes and stores it. |
| 🧮 **Fit Scoring (BERT)** | Calculates semantic similarity between your CV and job text using `SentenceTransformer`. |
| 🤖 **GPT Analysis** | Provides structured feedback: *Overview*, *Strong Alignment*, *Gaps*, *Transferable Skills*, *Recommendation*. |
| 🔍 **Job Search Integration** | Uses **SerpAPI** to fetch real-world job postings based on your preferences. |
| 🧩 **RAG + Memory** | Employs FAISS for retrieval and LangChain memory for continuous, contextual conversations. |

---

## 🧩 System Flow

1️⃣  User uploads CV (PDF)

              ↓

2️⃣ Text extracted → parsed → structured via spaCy

              ↓

3️⃣ Prepared for BERT → embedded into FAISS

              ↓

4️⃣ CandidateGPT agent created with shared memory

              ↓

5️⃣ User pastes a job ad → system detects & stores it

              ↓

6️⃣ BERT computes similarity score (0–1)

              ↓

7️⃣ GPT explains fit analysis (strengths, gaps, recommendations)

              ↓

8️⃣ User can continue chatting or request job searches

---

## 🏗️ Project Architecture

CVInsight/

├── fast_api.py # FastAPI backend (upload + chat endpoints)

├── agent_manager.py # Manages per-user memory & agent sessions

├── gpt_engine/

│ ├── candidate_gpt.py # CandidateGPT agent with tools & memory

├── cv_parser/

│ ├── extract_text.py # PDF text extraction (pdfplumber)

│ ├── parse_full_cv_spacy.py # NLP-based CV section parsing

│ ├── prepare_for_bert_text.py# Converts parsed CV into BERT-ready text

│ └── scorer.py # BERT similarity computation & labels

├── tools/

│ ├── serpapi_tool.py # Job search via Google SerpAPI

│ └──  explain_fit.py # Fit analysis tool injected into the agent

├── rag_utils.py # FAISS chunking & embedding utilities

├── config.py # Environment variable management

├── requirements.txt # Dependencies

└── Dockerfile / docker-compose.yml # Deployment setup

---

## ⚙️ Installation for Loocal Device

```bash
# 1️⃣ Clone the repo
git clone https://github.com/Semih-Kocadere/CVInsight.git
cd CVInsight

# 2️⃣ Create & activate environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3️⃣ Install dependencies
pip install -r requirements.txt

# 4️⃣ Add API keys
echo "OPENAI_API_KEY=your_api_key_here" > .env
echo "SERPAPI_KEY=your_serpapi_key_here" >> .env

# 5️⃣ Run the FastAPI backend
uvicorn fast_api:app --reload
Then visit http://localhost:8000/docs for the interactive Swagger UI.
```

## 🧠 How It Works
CV Parsing

→ Text extracted using pdfplumber

→ spaCy detects sections like skills, projects, experience.

→ Structured text converted into BERT-compatible format.

Embedding & Storage

→ CV converted into chunks and stored in a FAISS vector index.

→ Used later for semantic retrieval in conversations.

Job Detection & Saving

→ When the user pastes a job ad, the system automatically detects keywords like “job description”, “requirements”, etc.

→ Creates a new FAISS index for the job.

Fit Scoring (BERT)

→ all-mpnet-base-v2 computes cosine similarity between CV and job text.

Fit Explanation (GPT)
→ GPT-4o-mini generates structured feedback:

```bash
The uploaded CV file belongs to someone with experience in Python and expertise in areas like ML and DL. And let's say a job posting was made. The answer has a template like that.

## Fit Score: 0.78 – Very Good Match
Candidate demonstrates strong skills in Python, ML, and NLP, aligning well with key job requirements.

## Strong Alignment
• Experience in AI-driven systems and NLP  
• Familiarity with Docker & FastAPI stack  

## Gaps & Areas for Development
• Limited exposure to cloud deployment  
• Needs stronger DevOps familiarity

## Recommendation
Candidate is a strong fit; consider interview for ML-focused roles.
Memory & Continuity
→ Chat history stored via LangChain’s ConversationBufferMemory.
→ The bot “remembers” your CV, job, and previous discussions.

🧮 Fit Scoring Table
Score Range	Category	Description
  ≥ 0.90	✅ Excellent Match	Perfect alignment
0.70–0.89	🟢 Very Good Match	Strongly aligned
0.50–0.69	🟡 Moderate Match	Some gaps exist
0.40–0.49	🟠 Weak Match	Partial relevance
  < 0.40	🔴 Not Suitable	Misaligned
```

## 📡 API Usage Example
POST /upload_pdf
Uploads your CV (PDF) and initializes the agent.

POST /chat
```json
  json
{
  "query": "This is a Data Scientist job opening. We are looking for someone with experience in NLP, FastAPI and LangChain.",
  "pdf_name": "semih_cv"
}
```

Response
```json
  json
{
  "status": 200,
  "message": "✅ Job description successfully saved! You can now ask questions about the job requirements or check your suitability."
}
```
Follow-up

```json
{
  "query": "How suitable am I for this job?",
  "pdf_name": "semih_cv"
}
```
Response
```json
  json
{
  "status": 200,
  "message": "🟢 Fit Score: 0.82 | Very Good Match\nYou meet most requirements, with strong overlap in NLP and API development."
}
```

## 🧩 Tech Stack
Category	Tools & Frameworks

Backend	FastAPI, Uvicorn

Language Models	GPT-4o-mini / GPT-4.1-nano

Semantic Embeddings	OpenAI text-embedding-3-small, FAISS

NLP Parsing	spaCy, pdfplumber

Similarity Scoring	SentenceTransformer (all-mpnet-base-v2)

Agent Framework	LangChain (Tools, Memory, Zero-Shot ReAct)

Search Integration	SerpAPI

Containerization	Docker, docker-compose

## 🐳 Docker Deployment

docker build -t cvinsight .
docker run -p 8000:8000 cvinsight

or via docker-compose:

docker-compose up --build

## ⭐ Future Roadmap
🌍 Multi-language CV parsing (Turkish + English)

💾 Persistent vector storage (PostgreSQL + FAISS hybrid)

🧠 Fine-tuned GPT agent for HR vocabulary

📈 Visualization dashboard for candidate progress

🪄 Resume improvement suggestions via GPT-edit

🧑‍💻 Author
----------
Semih Kocadere

🌐 LinkedIn: www.linkedin.com/in/semih-kocadere-51b881297

💻 GitHub: www.github.com/Semih-Kocadere/

<div align="center"> Made with using <strong>LangChain + FastAPI + GPT + BERT + FAISS</strong> </div>
