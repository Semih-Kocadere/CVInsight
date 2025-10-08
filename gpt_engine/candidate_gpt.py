from typing import List, Optional
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.schema import HumanMessage, AIMessage

from config import OPENAI_API_KEY
from rag_utils import chunk_text, create_faiss_index, load_faiss_index
from tools.serpapi_tool import search_jobs
from tools.explain_fit import create_explain_fit_tool
from cv_parser.scorer import compute_similarity, categorize_score


class CandidateGPT:
    def __init__(
            self,
            model: str = "gpt-4o-mini",
            temperature: float = 0.3,
            max_tokens: int = 500,
            memory: Optional[ConversationBufferMemory] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.llm = ChatOpenAI(
            model=self.model,
            temperature=self.temperature,
            streaming=True,
            api_key=OPENAI_API_KEY,
            max_tokens=self.max_tokens,
        )

        # Memory - shared reference, not creating new
        self.memory = memory or ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output",
            input_key="input"
        )

        # tools + state
        self._tools: List[Tool] = []
        self._cv_retriever = None
        self._job_retriever = None
        self.agent = None

        # fit explanation texts
        self.cv_text_for_fit: str = ""
        self.job_text_for_fit: str = ""

        # Create explain_fit tool
        self.explain_fit_tool = create_explain_fit_tool(self)

        # build initial agent
        self._ensure_agent()

    def _ensure_agent(self):
        tools = [search_jobs, self.explain_fit_tool] + self._tools

        # Improved system message with clear instructions
        system_message = """You are an AI career assistant with persistent memory. You remember our previous conversations and can reference them naturally.

KEY RULES:
1. **TOOL USAGE LIMITS**: Each tool should be used MAXIMUM ONCE per user query
   - cv_retriever: Use ONCE for CV-related questions
   - job_retriever: Use ONCE for job-related questions  
   - search_jobs: Use ONCE for job searching
   - explain_fit: Use ONCE for CV-job comparisons

2. **MEMORY USAGE**: 
   - Always remember previous conversations
   - Reference past discussions when relevant
   - Build context from chat history
   - If user refers to "my CV" or "the job", use previous context

3. **RESPONSE STRATEGY**:
   - After using a tool ONCE, provide complete answer using retrieved info + memory
   - DO NOT call the same tool multiple times in one query
   - Use conversation history to avoid redundant tool calls
   - If information was retrieved before, reference it from memory

4. **CONVERSATION FLOW**:
   - Be natural and conversational
   - Show you remember previous discussions
   - Use phrases like "As we discussed earlier..." when appropriate
   - Provide comprehensive answers combining tool results with memory

Always provide helpful responses that demonstrate continuity and context awareness."""

        self.agent = initialize_agent(
            tools=tools,
            llm=self.llm,
            agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,  # Better for memory
            memory=self.memory,
            verbose=False,
            handle_parsing_errors=True,
            agent_kwargs={
                "system_message": system_message,
                "output_key": "output",
                "input_key": "input"
            },
            max_iterations=3,  # Increased but limited
            max_execution_time=45,
            early_stopping_method="generate"  # Generate instead of force
        )

    def _mk_cv_tool(self) -> Tool:
        def cv_func(q: str) -> str:
            try:
                docs = self._cv_retriever.invoke(q)[:5]  # Limit results
                result = "\n".join(doc.page_content for doc in docs)
                return f"CV Information:\n{result}\n\n[CV information retrieved - use this data to answer the query]"
            except Exception as e:
                return f"Error retrieving CV: {e}"

        return Tool(
            name="cv_retriever",
            description=(
                "Retrieve specific information from the candidate's CV (skills, experience, education, projects). "
                "Use this when you need CV details that aren't available in conversation history. "
                "Only use ONCE per query - the results will contain comprehensive CV information."
            ),
            func=cv_func,
        )

    def _mk_job_tool(self) -> Tool:
        def job_func(q: str) -> str:
            try:
                docs = self._job_retriever.invoke(q)[:5]  # Limit results
                result = "\n".join(doc.page_content for doc in docs)
                return f"Job Description Information:\n{result}\n\n[Job information retrieved - use this data to answer the query]"
            except Exception as e:
                return f"Error retrieving job info: {e}"

        return Tool(
            name="job_retriever",
            description=(
                "Retrieve information from job description (requirements, responsibilities, qualifications). "
                "Use this when you need job details that aren't available in conversation history. "
                "Only use ONCE per query - the results will contain comprehensive job information."
            ),
            func=job_func,
        )

    def set_cv_from_text(self, cv_text: str, persist_path: str):
        chunks = chunk_text(cv_text, chunk_size=400, chunk_overlap=50)
        vs = create_faiss_index(chunks, persist_path)
        self._cv_retriever = vs.as_retriever(search_kwargs={"k": 5})
        self.cv_text_for_fit = cv_text

        self._tools = [t for t in self._tools if t.name != "cv_retriever"]
        self._tools.append(self._mk_cv_tool())
        self._ensure_agent()

    def set_cv_from_existing_index(self, path: str, raw_text_for_fit: str = ""):
        vs = load_faiss_index(path)
        self._cv_retriever = vs.as_retriever(search_kwargs={"k": 5})
        if raw_text_for_fit:
            self.cv_text_for_fit = raw_text_for_fit

        self._tools = [t for t in self._tools if t.name != "cv_retriever"]
        self._tools.append(self._mk_cv_tool())
        self._ensure_agent()

    def set_job_from_text(self, job_text: str, persist_path: str):
        chunks = chunk_text(job_text, chunk_size=400, chunk_overlap=60)
        vs = create_faiss_index(chunks, persist_path)
        self._job_retriever = vs.as_retriever(search_kwargs={"k": 5})
        self.job_text_for_fit = job_text

        self._tools = [t for t in self._tools if t.name != "job_retriever"]
        self._tools.append(self._mk_job_tool())
        self._ensure_agent()

    def set_job_from_existing_index(self, path: str, raw_text_for_fit: str = ""):
        vs = load_faiss_index(path)
        self._job_retriever = vs.as_retriever(search_kwargs={"k": 5})
        if raw_text_for_fit:
            self.job_text_for_fit = raw_text_for_fit

        self._tools = [t for t in self._tools if t.name != "job_retriever"]
        self._tools.append(self._mk_job_tool())
        self._ensure_agent()

    def explain_fit(self, score: float = None, label: str = "", comment: str = "", cv_text: str = "",
                    job_text: str = ""):
        cv_snip = (cv_text or self.cv_text_for_fit or "")[:2000]
        job_snip = (job_text or self.job_text_for_fit or "")[:2000]

        if score is None and cv_snip and job_snip:
            score = compute_similarity(cv_snip, job_snip)
            label, comment = categorize_score(score, return_full=True)

        if not cv_snip or not job_snip:
            yield "⚠️ Need both CV and Job Description to perform comparison."
            return

        system = (
            "You are an HR analyst. Use only the provided JOB and CV snippets; do not invent facts. "
            "Write concise, structured English analysis. Be pragmatic and concrete. "
            "Always start with the fit score and category information in your response."
        )
        user = f"""
CANDIDATE FIT ANALYSIS REQUEST:

Fit Score: {round(score or 0, 3)} | Category: {label}
Assessment Note: {comment}

[JOB DESCRIPTION]
{job_snip}

[CANDIDATE CV]
{cv_snip}

Please provide a comprehensive fit analysis with the following structure:

## Fit Score: {round(score or 0, 3)}/1.0 - {label}
{comment}

## Overview
• [2-3 bullet points summarizing the overall match quality]

## Strong Alignment  
• [Concrete matching skills and experiences from CV that align with job requirements]

## Gaps & Areas for Development
• [Missing or insufficient areas where candidate doesn't meet job requirements]

## Transferable Skills
• [Related experience and skills that could help bridge gaps]

## Recommendation
[2-3 crisp sentences with actionable next steps and hiring recommendation]
"""

        collected = ""
        try:
            for chunk in self.llm.stream(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}]
            ):
                piece = getattr(chunk, "content", "") or ""
                collected += piece
                if piece:
                    yield piece
        except Exception as e:
            yield f"Error generating explanation: {e}"
            return

    def ask(self, query: str):
        """Enhanced ask method with better memory handling and tool management"""
        if not self.agent:
            yield "⚠️ CV is not set yet. Upload your CV text first."
            return

        query_lower = query.lower()

        # Direct fit/comparison handling
        fit_keywords = [
            "compare", "comparison", "match", "matching", "fit", "fitting", "alignment", "aligned",
            "against", "versus", "vs", "vs.", "suitable", "suitability", "compatible", "compatibility",
            "appropriate", "appropriateness", "qualified", "qualification match", "best fit", "close fit",
            "good fit", "perfect fit", "how do i match", "how well do i fit", "how do i compare",
            "how suitable", "am i suitable", "is this a match", "does this match", "do i fit",
            "do i match", "am i a good fit", "how do i stack up", "how do i rank", "how do i score"
        ]

        if any(kw in query_lower for kw in fit_keywords) and self._job_retriever:
            try:
                if self.cv_text_for_fit and self.job_text_for_fit:
                    score = compute_similarity(self.cv_text_for_fit, self.job_text_for_fit)
                    label, comment = categorize_score(score, return_full=True)

                    for piece in self.explain_fit(score, label, comment):
                        yield piece
                    return
            except Exception as e:
                yield f"⚠️ Error computing fit: {e}"

        try:
            # Use invoke with proper error handling
            result = self.agent.invoke({"input": query})

            # Extract response
            if isinstance(result, dict):
                answer = result.get("output", "").replace("Final Answer:", "").strip()
            else:
                answer = str(result).strip()

            steps = result.get("intermediate_steps", []) if isinstance(result, dict) else []

        except Exception as e:
            error_msg = str(e).lower()
            if "iteration limit" in error_msg or "time limit" in error_msg:
                yield "I found some information but reached the processing limit. Let me provide what I can based on your query and our previous conversation."
            else:
                yield f"⚠️ Error: {e}"
            return

        # Main output
        if answer:
            yield answer
        else:
            yield "I couldn't generate a complete response. Could you please rephrase your question?"

        # Handle job search results
        try:
            for step in steps:
                if hasattr(step, '__len__') and len(step) >= 2:
                    tool_name = getattr(step[0], "tool", "") if hasattr(step[0], "tool") else ""
                    if tool_name == "search_jobs":
                        obs = str(step[1]).strip().split("\n")
                        for line in obs:
                            if "http" in line:
                                yield f"\n🔗 {line.strip()}"
        except Exception:
            pass

    def get_conversation_history(self) -> str:
        """Get conversation history for debugging"""
        messages = self.memory.chat_memory.messages
        if not messages:
            return "No conversation history."

        history = "Conversation History:\n"
        for i, msg in enumerate(messages[-10:]):
            msg_type = "Human" if isinstance(msg, HumanMessage) else "Assistant"
            content = msg.content[:150] + "..." if len(msg.content) > 150 else msg.content
            history += f"{i + 1}. {msg_type}: {content}\n\n"

        return history