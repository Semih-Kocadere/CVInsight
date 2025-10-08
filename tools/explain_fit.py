import json
from langchain.agents import Tool
from langchain_core.tools import tool


class FitExplainer:
    """Stateful fit explainer that can be injected with agent reference"""

    def __init__(self):
        self.agent = None

    def set_agent(self, agent):
        self.agent = agent

    def explain(self, input_str: str) -> str:
        """
        Expect a JSON string like:
        {"score": 0.73, "label": "🟡 Moderate Match", "comment": "…", "cv_text":"…", "job_text":"…"}
        """
        if not self.agent:
            return "Error: Agent not available for fit explanation."

        try:
            data = json.loads(input_str) if isinstance(input_str, str) else (input_str or {})
        except Exception:
            data = {}

        score = float(data.get("score", 0.0))
        label = str(data.get("label", ""))
        comment = str(data.get("comment", ""))
        cv_text = str(data.get("cv_text", ""))
        job_text = str(data.get("job_text", ""))

        # Collect all chunks from the generator
        result = ""
        try:
            for chunk in self.agent.explain_fit(score, label, comment, cv_text=cv_text, job_text=job_text):
                result += chunk
        except Exception as e:
            return f"Error generating fit explanation: {e}"

        return result


# Create a single instance
_fit_explainer = FitExplainer()


@tool("explain_fit")
def _explain_fit_tool(input_str: str) -> str:
    """Generate structured fit explanation using the injected agent"""
    return _fit_explainer.explain(input_str)


def create_explain_fit_tool(agent) -> Tool:
    """Factory function to create explain_fit tool with agent dependency injection"""
    _fit_explainer.set_agent(agent)

    return Tool(
        name="explain_fit",
        description=(
            "Generate a structured English fit explanation comparing CV with Job Description. "
            "Use this when user asks about fit, match, comparison between their CV and a job posting. "
            "INPUT MUST BE JSON string with keys: score, label, comment, "
            "and optionally cv_text, job_text."
        ),
        func=_fit_explainer.explain,
    )