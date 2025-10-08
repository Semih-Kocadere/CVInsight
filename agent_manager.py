from typing import Dict, Any
from langchain.memory.chat_message_histories import ChatMessageHistory
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage


class AgentManager:
    def __init__(self):
        self.agents: Dict[str, Any] = {}
        self.histories: Dict[str, ChatMessageHistory] = {}
        self.memories: Dict[str, ConversationBufferMemory] = {}

    def get_or_create_history(self, session_id: str) -> ChatMessageHistory:
        """Get or create chat message history"""
        if session_id not in self.histories:
            self.histories[session_id] = ChatMessageHistory()
        return self.histories[session_id]

    def get_or_create_memory(self, session_id: str) -> ConversationBufferMemory:
        """Get or create conversation buffer memory with shared history"""
        if session_id not in self.memories:
            history = self.get_or_create_history(session_id)
            self.memories[session_id] = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                chat_memory=history,  # Shared reference
                output_key="output",
                input_key="input"
            )
        return self.memories[session_id]

    def set_agent(self, session_id: str, agent: Any):
        """Set agent for session"""
        self.agents[session_id] = agent

    def get_agent(self, session_id: str):
        """Get agent for session"""
        return self.agents.get(session_id)

    def has_agent(self, session_id: str) -> bool:
        """Check if agent exists for session"""
        return session_id in self.agents

    def add_conversation(self, session_id: str, human_message: str, ai_message: str):
        """Manually add conversation to memory (for debugging/testing)"""
        memory = self.get_or_create_memory(session_id)
        memory.chat_memory.add_user_message(human_message)
        memory.chat_memory.add_ai_message(ai_message)

    def clear_session(self, session_id: str):
        """Clear all session data"""
        if session_id in self.agents:
            del self.agents[session_id]
        if session_id in self.histories:
            del self.histories[session_id]
        if session_id in self.memories:
            del self.memories[session_id]

    def get_conversation_summary(self, session_id: str) -> str:
        """Get conversation summary for debugging"""
        if session_id not in self.memories:
            return "No conversation history found."

        memory = self.memories[session_id]
        messages = memory.chat_memory.messages

        if not messages:
            return "No messages in conversation history."

        summary = f"Session '{session_id}' has {len(messages)} messages:\n\n"
        for i, msg in enumerate(messages[-8:]):  # Last 8 messages
            if isinstance(msg, HumanMessage):
                prefix = "Human"
            elif isinstance(msg, AIMessage):
                prefix = "Assistant"
            else:
                prefix = f"Unknown({type(msg).__name__})"

            content = msg.content[:120] + "..." if len(msg.content) > 120 else msg.content
            summary += f"{i + 1}. {prefix}: {content}\n\n"

        return summary

    def get_memory_stats(self) -> Dict[str, int]:
        """Get memory statistics"""
        return {
            "total_sessions": len(self.memories),
            "active_agents": len(self.agents),
            "total_histories": len(self.histories)
        }