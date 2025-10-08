import os
import tempfile
from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from langchain.memory import ConversationBufferMemory

from cv_parser.extract_text import extract_text_from_pdf
from cv_parser.parse_full_cv_spacy import parse_full_cv_spacy
from cv_parser.prepare_for_bert_text import prepare_full_cv_for_bert
from rag_utils import create_faiss_index, chunk_text

from gpt_engine.candidate_gpt import CandidateGPT
from agent_manager import AgentManager

app = FastAPI(
    title="CVInsight API",
    description="Upload CV once. Paste a Job Description once in chat. Ask anything.",
    version="3.4.4",
    worker=1,
)

BASE_INDEX_DIR = "faiss_indexes"
os.makedirs(BASE_INDEX_DIR, exist_ok=True)

agent_manager = AgentManager()


def cv_index_path(name: str) -> str:
    return os.path.join(BASE_INDEX_DIR, f"cv_{name}")


def job_index_path(name: str) -> str:
    return os.path.join(BASE_INDEX_DIR, f"job_{name}")


def exists_faiss(path: str) -> bool:
    return os.path.exists(os.path.join(path, "index.faiss"))


def _dump_text(path: str, txt: str):
    try:
        with open(f"{path}_text.txt", "w", encoding="utf-8") as f:
            f.write(txt or "")
    except Exception:
        pass


def _load_text(path: str) -> str:
    try:
        with open(f"{path}_text.txt", "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def seems_like_job_text(text: str) -> bool:
    """Enhanced job description detection with better accuracy"""
    if not text or len(text.strip()) < 150:  # Minimum length check
        return False

    t = text.lower()

    # Strong job posting indicators (high weight)
    strong_job_indicators = [
        # EN — section labels / openings
        "job description", "position description", "role description", "job overview",
        "job details", "position overview", "role overview", "about the role",
        "about this role", "about this job", "position summary", "role summary",
        "job summary", "opportunity", "career opportunity", "job opening", "vacancy",
        "we are hiring", "we're hiring", "hiring now", "join our team",
        "we are looking for", "we're looking for", "we are seeking", "we're seeking",
        "jd:", "job desc", "role purpose", "mission of the role", "scope of the role",
        # TR — giriş / başlıklar
        "iş ilanı", "iş tanımı", "rol tanımı", "pozisyon tanımı", "pozisyon özeti",
        "rol özeti", "bu pozisyon hakkında", "bu rol hakkında", "fırsat", "kariyer fırsatı",
        "açık pozisyon", "açık ilan", "ekibimize katıl", "ekibimize dahil ol",
        "aranan aday", "aranan kişi", "pozisyon amacı", "rolün amacı"
    ]

    # Responsibility indicators (medium weight)
    responsibility_indicators = [
        # EN
        "responsibilities", "key responsibilities", "primary responsibilities",
        "main responsibilities", "core responsibilities", "duties", "key duties",
        "primary duties", "tasks", "day-to-day", "what you'll do", "what you will do",
        "what you will be doing", "your responsibilities", "role & responsibilities",
        "deliverables", "objectives", "outcomes", "accountabilities", "ownership",
        "you will", "you'll", "in this role you will",
        # TR
        "sorumluluklar", "temel sorumluluklar", "görevler", "görev tanımı",
        "ana görevler", "günlük görevler", "rol ve sorumluluklar",
        "teslimatlar", "hedefler", "çıktılar", "sahiplik alanları", "yapacaklarınız",
        "bu rolde", "bu pozisyonda yapacaklarınız"
    ]

    # Requirement indicators (medium weight)
    requirement_indicators = [
        # EN
        "requirements", "key requirements", "basic requirements", "minimum requirements",
        "required", "must have", "must-have", "should have", "nice to have", "nice-to-have",
        "qualifications", "required qualifications", "preferred qualifications",
        "desired skills", "required skills", "skills required", "experience required",
        "experience in", "years of experience", "education", "degree in",
        "what we're looking for", "what we're looking for", "what you bring",
        "who you are", "what you'll need", "eligibility", "selection criteria",
        "competencies", "knowledge, skills and abilities", "kpi", "okrs",
        # Abbrev headers
        "req:", "reqs:", "requirements:", "qualifications:", "skills:", "experience:",
        # TR
        "gereksinimler", "gereklilikler", "nitelikler", "aranan nitelikler",
        "gerekli nitelikler", "tercih edilen nitelikler", "tercihen",
        "gerekli beceriler", "istenen beceriler", "deneyim", "deneyim gereksinimi",
        "en az", "yıl deneyim", "eğitim", "lisans", "yüksek lisans",
        "aradığımız", "beklenen", "aday profili", "kimler başvurabilir", "uygunluk şartları",
        "yetkinlikler", "bilgi, beceri ve yetkinlikler"
    ]

    # Turkish equivalents / generic Turkish cues (extra coverage)
    turkish_indicators = [
        "iş ilanı", "iş tanımı", "pozisyon", "rol", "görev", "sorumluluk", "sorumluluklar",
        "nitelikler", "aranan nitelikler", "gerekli nitelikler", "gereksinimler",
        "şartlar", "başvuru koşulları", "başvuru şartları", "çalışma şekli",
        "uzaktan", "hibrit", "ofis", "lokasyon", "departman", "maaş", "ücret",
        "yan haklar", "ek haklar", "servis", "yemek", "prim", "ikramiye",
        "kariyer fırsatı", "pozisyon özeti", "görev tanımı", "aday profili",
        "başvuru", "son başvuru tarihi", "ilan no", "kıdem", "seviye",
        "junior", "mid", "senior", "lead", "principal", "stajyer", "intern"
    ]

    # Company/hiring indicators (low weight but helpful)
    company_indicators = [
        # EN
        "company", "organization", "department", "team", "office", "on-site", "onsite",
        "remote", "hybrid", "workplace", "work schedule", "working hours", "shift",
        "benefits", "perks", "compensation", "salary", "salary range", "pay", "bonus",
        "equity", "stock options", "insurance", "health insurance", "medical",
        "dental", "vision", "retirement", "pension", "401k", "pto", "vacation",
        "holiday", "apply", "apply now", "how to apply", "application process",
        "recruitment process", "interview process", "screening", "referral",
        # TR
        "şirket", "kurum", "organizasyon", "departman", "ekip", "ofis",
        "çalışma saatleri", "vardiya", "yan haklar", "yan faydalar",
        "ücret", "maaş aralığı", "prim", "ikramiye", "hisse", "opsiyon",
        "sigorta", "sağlık sigortası", "yemek kartı", "yol yardımı", "servis",
        "izin", "tatil", "resmi tatil", "başvur", "hemen başvur", "başvuru süreci",
        "mülakat süreci", "işe alım süreci", "ön değerlendirme", "referans"
    ]

    # Count matches
    strong_matches = sum(1 for indicator in strong_job_indicators if indicator in t)
    resp_matches = sum(1 for indicator in responsibility_indicators if indicator in t)
    req_matches = sum(1 for indicator in requirement_indicators if indicator in t)
    turkish_matches = sum(1 for indicator in turkish_indicators if indicator in t)
    company_matches = sum(1 for indicator in company_indicators if indicator in t)

    # Structural indicators
    has_bullets = ("•" in text) or ("\n- " in text) or ("\n* " in text)
    has_sections = text.count("\n\n") >= 2  # Multiple paragraphs
    is_substantial = len(text) > 500

    # Scoring system
    score = 0
    score += strong_matches * 3  # High weight for strong indicators
    score += resp_matches * 2  # Medium weight for responsibilities
    score += req_matches * 2  # Medium weight for requirements
    score += turkish_matches * 2  # Medium weight for Turkish
    score += company_matches * 1  # Low weight for general company terms

    if has_bullets: score += 2
    if has_sections: score += 1
    if is_substantial: score += 1

    # Return True if score is high enough
    return score >= 4


class ChatRequest(BaseModel):
    query: str
    pdf_name: str

@app.post("/upload_pdf")
async def upload_cv(pdf: UploadFile = File(...), pdf_name: str = Form(...)):
    """Upload and process CV, create agent with CV retriever"""

    # Validate inputs
    if not pdf_name.strip():
        return {"status": 400, "message": "❌ PDF name cannot be empty."}

    if not pdf.filename.lower().endswith('.pdf'):
        return {"status": 400, "message": "❌ Only PDF files are accepted."}

    # Process PDF
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        try:
            content = await pdf.read()
            if len(content) == 0:
                return {"status": 400, "message": "❌ PDF file is empty."}
            tmp.write(content)
            tmp_path = tmp.name
        except Exception as e:
            return {"status": 500, "message": f"❌ PDF could not be read: {e}"}

    try:
        # Extract text from PDF
        raw_text = extract_text_from_pdf(tmp_path)
        if not raw_text.strip():
            return {"status": 400, "message": "❌ No text could be extracted from the PDF."}

        # Parse and prepare CV text
        parsed_cv = parse_full_cv_spacy(raw_text)
        bert_text = prepare_full_cv_for_bert(parsed_cv)

        if not bert_text.strip():
            return {"status": 400, "message": "❌ Structured data could not be extracted from CV."}

    except Exception as e:
        return {"status": 500, "message": f"❌ CV could not be processed: {e}"}
    finally:
        os.unlink(tmp_path)  # Clean up temp file

    # Create or get agent with shared memory
    try:
        # Get shared memory from agent manager
        shared_memory = agent_manager.get_or_create_memory(pdf_name)

        # Create agent with shared memory
        agent = CandidateGPT(
            memory=shared_memory,  # Pass shared memory reference
            model="gpt-4o-mini",
            temperature=0.3,
            max_tokens=500
        )

        # Set up CV retriever
        cv_path = cv_index_path(pdf_name)
        agent.set_cv_from_text(bert_text, cv_path)
        _dump_text(cv_path, bert_text)

        # Load existing job if available
        job_path = job_index_path(pdf_name)
        if exists_faiss(job_path):
            try:
                job_text = _load_text(job_path)
                if job_text:
                    agent.set_job_from_existing_index(job_path, raw_text_for_fit=job_text)
            except Exception:
                pass

        # Store agent in manager
        agent_manager.set_agent(pdf_name, agent)

    except Exception as e:
        return {"status": 500, "message": f"⚠️ Agent could not be created: {e}"}

    return {
        "status": 200,
        "message": f"✅ CV '{pdf_name}' uploaded successfully. You can now ask questions about your CV, search for job postings, or paste a job description."
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """Main chat endpoint with improved error handling"""

    query = (req.query or "").strip()
    pdf_name = (req.pdf_name or "").strip()  # Simplified from list handling

    if not query:
        return {"status": 400, "message": "⚠️ Question cannot be empty."}
    if not pdf_name:
        return {"status": 400, "message": "⚠️ pdf_name must be specified."}
    # Check if CV exists
    cv_path = cv_index_path(pdf_name)
    if not exists_faiss(cv_path):
        return {"status": 400, "message": f"⚠️ No CV found for '{pdf_name}'. Please upload the CV first."}

    # Get or create agent with shared memory
    agent = agent_manager.get_agent(pdf_name)
    if not agent:
        try:
            # Get shared memory
            shared_memory = agent_manager.get_or_create_memory(pdf_name)

            # Create new agent with shared memory
            agent = CandidateGPT(
                memory=shared_memory,
                model="gpt-4o-mini",
                temperature=0.3,
                max_tokens=500
            )

            # Load CV retriever
            bert_text = _load_text(cv_path)
            if bert_text:
                agent.set_cv_from_existing_index(cv_path, raw_text_for_fit=bert_text)

            # Load job retriever if exists
            job_path = job_index_path(pdf_name)
            if exists_faiss(job_path):
                job_text = _load_text(job_path)
                if job_text:
                    agent.set_job_from_existing_index(job_path, raw_text_for_fit=job_text)

            agent_manager.set_agent(pdf_name, agent)

        except Exception as e:
            return {"status": 500, "message": f"⚠️ Agent could not be loaded: {e}"}

    # Check if user is pasting a job description
    job_path = job_index_path(pdf_name)
    if seems_like_job_text(query):
        try:
            # Remove existing job index if it exists
            if exists_faiss(job_path):
                import shutil
                shutil.rmtree(job_path, ignore_errors=True)
                os.makedirs(job_path, exist_ok=True)

            # Save new job description
            agent.set_job_from_text(query, job_path)
            _dump_text(job_path, query)

            # Add this interaction to conversation memory
            agent_manager.add_conversation(
                pdf_name,
                "I'm sharing a job description with you.",
                "✅ Job description successfully saved! You can now ask questions about the job requirements, compare your CV with the job posting, or see your suitability analysis."
            )

            return {
                "status": 200,
                "message": "✅ Job description successfully saved! You can now:\n\n" +
                           "• Ask questions about the job requirements\n" +
                           "• Compare your CV with the job posting\n" +
                           "• See your suitability analysis\n\n" +
                           "Example questions: 'What are the requirements for this job?', 'How suitable am I for this job?', 'What are my missing skills?'"
            }
        except Exception as e:
            return {"status": 500, "message": f"⚠️ Job description could not be saved: {e}"}

    # Process normal chat query
    try:
        response_parts = []
        for piece in agent.ask(query):
            response_parts.append(piece)

        final_response = ("".join(response_parts)).strip()

        if not final_response:
            final_response = "Sorry, I couldn't answer this question. Could you try asking it differently?"

        return {"status": 200, "message": final_response}

    except Exception as e:
        return {"status": 500, "message": f"⚠️ Question could not be processed: {e}"}
