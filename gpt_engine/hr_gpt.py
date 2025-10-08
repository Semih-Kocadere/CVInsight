from typing import Optional
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from rag_utils import load_faiss_index
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.schema import SystemMessage, HumanMessage

class HRGPT:
    """
    Job + CV değerlendirme (katı QA) ve açıklama.
    - set_cv_and_job_faiss(cv_index_path, job_index_path)
    - explain(score, cv_text, job_text, label, comment)  -> yield chunks
    - ask_for_hr(query) -> yield single answer (QA)
    """
    cv_text: str = ""
    job_text: str = ""

    def __init__(
        self,
        model: str = "gpt-4.1-nano",
        temperature: float = 0.4,
        max_tokens: int = 600,
        memory: Optional[ConversationBufferMemory] = None,
    ):
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            streaming=True,
            max_tokens=max_tokens,
        )
        self.memory = memory or ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
        )
        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None

    def set_cv_and_job_faiss(self, cv_index_path: str, job_index_path: str):
        cv_vs = load_faiss_index(cv_index_path)
        job_vs = load_faiss_index(job_index_path)
        cv_vs.merge_from(job_vs)
        self.vectorstore = cv_vs
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 8})

        QA_PROMPT = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "Aşağıda CV ve iş ilanından gelen KAYNAK PARÇALAR var.\n"
                "Sadece bu parçalara dayanarak yanıt ver. Kaynakta yoksa 'Kaynaklarda yeterli bilgi yok.' de.\n\n"
                "KAYNAK PARÇALAR:\n{context}\n\n"
                "Soru: {question}\n\n"
                "Yanıtı kısa, maddeli ve Türkçe ver."
            ),
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.retriever,
            chain_type="stuff",
            chain_type_kwargs={"prompt": QA_PROMPT},
            return_source_documents=False,
            verbose=False,
        )

    def explain(self, score: float, cv_text: str, job_text: str, label: str, comment: str):
        system = SystemMessage(content=(
            "You are an HR assistant. Use only information present in the provided JOB and CV snippets. "
            "Do not invent facts. Write Turkish. Sections: Summary, Strengths, Gaps & Risks, Recommendations, Interview Prep."
        ))

        prompt = f"""Fit Score: {round(score, 3)} | Category: {label}
Note: {comment}

[JOB]
{(job_text or '')[:2000]}

[CV]
{(cv_text or '')[:2000]}

Yukarıdaki CV ile iş ilanını değerlendir. Beş bölüm kullan:
Summary:
Strengths:
Gaps & Risks:
Recommendations:
Interview Prep:
"""
        human = HumanMessage(content=prompt)

        collected = ""
        for chunk in self.llm.stream([system, human]):
            piece = getattr(chunk, "content", "") or ""
            collected += piece
            if piece:
                yield piece

        # memory'ye ekle
        self.memory.chat_memory.add_user_message("Explain fit for CV vs Job.")
        self.memory.chat_memory.add_ai_message(collected)

    def ask_for_hr(self, query: str):
        if not self.qa_chain:
            yield "❌ HR retriever not initialized."
            return
        try:
            answer = self.qa_chain.run(query)
            yield answer
            self.memory.chat_memory.add_user_message(query)
            self.memory.chat_memory.add_ai_message(answer)
        except Exception as e:
            yield f"⚠️ HR QA error: {str(e)}"
