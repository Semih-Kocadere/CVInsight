import streamlit as st
import tempfile

from cv_parser.extract_text import extract_text_from_pdf
from cv_parser.parse_full_cv_spacy import parse_full_cv_spacy
from cv_parser.prepare_for_bert_text import prepare_full_cv_for_bert
from cv_parser.scorer import compute_similarity, categorize_score

from rag_utils import chunk_text, create_faiss_index
from tools.serpapi_tool import search_jobs

from gpt_engine.hr_gpt import HRGPT
from gpt_engine.candidate_gpt import CandidateGPT


st.set_page_config(page_title="CVInsight – Smart CV Assistant", layout="wide")
st.title("💼 CVInsight")

# Oturum Başlatıcı
def init_session():
    for key in [
        "job_text", "cv_text", "bert_text", "score", "label", "comment",
        "initial_explanation", "chat_history"
    ]:
        if key not in st.session_state:
            st.session_state[key] = None if key != "chat_history" else []
init_session()

# Rol seçimi
role = st.radio("Rolünüzü Seçin:", ["HR", "Candidate"], horizontal=True)

# HR Paneli
if role == "HR":
    st.header("🧑‍💼 HR Panel")
    st.markdown("İş ilanı ve adayın CV'sini yükleyin:")

    job_file = st.file_uploader("📄 İş İlanı (TXT)", type=["txt"], key="hr_job")
    cv_file = st.file_uploader("👤 CV (PDF)", type=["pdf"], key="hr_cv")

    if job_file and cv_file and st.button("🔍 Analizi Başlat"):
        job_text = job_file.read().decode("utf-8")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(cv_file.read())
            tmp_path = tmp.name

        cv_text = extract_text_from_pdf(tmp_path)
        parsed = parse_full_cv_spacy(cv_text)
        bert_text = prepare_full_cv_for_bert(parsed)
        score = compute_similarity(bert_text, job_text)
        label, comment = categorize_score(score, return_full=True)

        agent = HRGPT()

        st.session_state.update({
            "job_text": job_text,
            "cv_text": cv_text,
            "bert_text": bert_text,
            "score": score,
            "label": label,
            "comment": comment,
            "initial_explanation": "",
            "chat_history": []
        })

        def build_faiss():
            if st.session_state["cv_text"] and st.session_state["job_text"]:
                 agent.set_cv_and_job(
                    cv_text=st.session_state["cv_text"],
                    job_text=st.session_state["job_text"]
                )

        st.success("✅ Analiz tamamlandı.")
        st.markdown(f"Score: `{round(score, 3)}`")
        st.markdown(f"Category: {label}")
        st.markdown(f"Comment: {comment}")
        st.markdown("📋 GPT Açıklaması")

        placeholder = st.empty()
        explanation = ""
        for token in agent.explain(score, bert_text, job_text, label, comment):
            explanation += token
            placeholder.markdown(explanation)

        st.session_state.initial_explanation = explanation
        st.session_state.chat_history.append(("Sistem", explanation))

    # Soru Cevap
    if st.session_state.initial_explanation:
        st.markdown("---")
        st.markdown("💬 Başka bir sorunuz var mı?")
        user_q = st.text_input("Soru", key="hr_q")

        if st.button("💬 Cevapla") and user_q.strip():
            agent = HRGPT()
            st.markdown(f"👤 {user_q}**")
            st.markdown("🤖**")
            placeholder = st.empty()
            full_text = ""

            for token in agent.ask_for_hr(
                query=user_q
            ):
                full_text += token
                placeholder.markdown(full_text)

            st.session_state.chat_history.append((user_q, full_text))

# === Candidate Paneli ===
if role == "Candidate":
    st.header("🎓 Candidate Panel")
    st.markdown("Merhaba! Size nasıl yardımcı olabilirim?")
    st.markdown("Lütfen CV’nizi yükleyin, size özel bir asistan oluşturalım.")

    cv_file = st.file_uploader("📤 CV (PDF)", type=["pdf"], key="cand_cv")

    if cv_file and st.button("📥 CV’yi Yükle ve Ajanı Başlat"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(cv_file.read())
            tmp_path = tmp.name

        # === CV Metni çıkar, ayrıştır, bert formatına çevir
        raw_cv = extract_text_from_pdf(tmp_path)
        parsed = parse_full_cv_spacy(raw_cv)
        bert_text = prepare_full_cv_for_bert(parsed)

        # === CandidateGPT Zero-Shot Agent başlat
        agent = CandidateGPT()
        agent.set_cv(bert_text)

        # === Session’a kaydet
        st.session_state["candidate_agent"] = agent
        st.session_state["cv_text"] = raw_cv
        st.success("✅ CV yüklendi ve akıllı asistan hazır!")

    # Akıllı Agent Sohbeti
    if "candidate_agent" in st.session_state:
        st.markdown("---")
        st.subheader("💬 Sorularınızı yazabilirsiniz")

        user_q = st.text_input("Sorunuz", key="cand_q")
        if st.button("🗨️ Cevapla") and user_q.strip():
            agent = st.session_state["candidate_agent"]
            st.markdown(f"👤 **{user_q}**")
            placeholder = st.empty()
            full_resp = ""

            for chunk in agent.ask(user_q):
                full_resp += chunk
                placeholder.markdown(full_resp)

            st.session_state.chat_history.append((user_q, full_resp))
