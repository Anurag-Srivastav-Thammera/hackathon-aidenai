from .utils import chunk_document
from .agents import get_summary_agent, get_action_agent, get_risk_agent
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List
import operator

# Define the state for our graph
class AgentState(TypedDict):
    original_document: str
    document_chunks: List[str]
    current_chunk_index: int
    running_summary: str
    final_summary: str
    action_items: dict
    risks_and_issues: dict

class Orchestrator:
    def __init__(self):
        self.workflow = self._build_graph()

    def _build_graph(self):
        # Initialize the graph
        workflow = StateGraph(AgentState)

        # Define the nodes
        workflow.add_node("chunk_document", self.chunk_document_node)
        workflow.add_node("summarize_chunk", self.summarize_chunk_node)
        workflow.add_node("extract_actions", self.extract_actions_node)
        workflow.add_node("extract_risks", self.extract_risks_node)
        workflow.add_node("finalize", self.finalize_node)

        # Set the entry point
        workflow.set_entry_point("chunk_document")

        # Add edges
        workflow.add_edge("chunk_document", "summarize_chunk")
        workflow.add_conditional_edges(
            "summarize_chunk",
            self.decide_to_continue_summarizing,
            {
                "continue": "summarize_chunk",
                "end": "extract_actions"
            }
        )
        workflow.add_edge("extract_actions", "extract_risks")
        workflow.add_edge("extract_risks", "finalize")
        workflow.add_edge("finalize", END)
        
        # Compile the graph
        return workflow.compile()

    # Node functions
    def chunk_document_node(self, state: AgentState):
        print("--- Splitting document into chunks ---")
        chunks = chunk_document(state['original_document'])
        return {"document_chunks": chunks, "current_chunk_index": 0, "running_summary": ""}

    def summarize_chunk_node(self, state: AgentState):
        print(f"--- Summarizing chunk {state['current_chunk_index'] + 1}/{len(state['document_chunks'])} ---")
        summary_agent = get_summary_agent()
        
        chunk = state['document_chunks'][state['current_chunk_index']]
        running_summary = state['running_summary']
        
        response = summary_agent.invoke({
            "document_chunk": chunk,
            "running_summary": running_summary
        })
        
        new_summary = response.content
        
        return {
            "running_summary": new_summary,
            "current_chunk_index": state['current_chunk_index'] + 1
        }

    def extract_actions_node(self, state: AgentState):
        print("--- Agent 2: Action & Dependency Extraction Agent is working ---")
        action_agent = get_action_agent()
        # Using the final summary as context for high-level tasks, 
        # but could be improved to look at original chunks if needed.
        final_summary = state['running_summary']
        
        actions_data = action_agent.invoke({"document_context": final_summary})
        return {"action_items": actions_data, "final_summary": final_summary}

    def extract_risks_node(self, state: AgentState):
        print("--- Agent 3: Risk & Open-Issues Agent is working ---")
        risk_agent = get_risk_agent()
        
        risks_data = risk_agent.invoke({"document_context": state['final_summary']})
        return {"risks_and_issues": risks_data}

    def finalize_node(self, state: AgentState):
        print("--- Coordination Layer: Finalizing all structured insights ---")
        return {}

    # Conditional edge logic
    def decide_to_continue_summarizing(self, state: AgentState):
        if state['current_chunk_index'] < len(state['document_chunks']):
            return "continue"
        else:
            return "end"

    def process_document(self, document_text: str):
        """
        Runs the orchestration process on a given document.
        """
        initial_state = {
            "original_document": document_text,
            "document_chunks": [],
            "current_chunk_index": 0,
            "running_summary": "",
            "final_summary": "",
            "action_items": {},
            "risks_and_issues": {}
        }
        final_state = self.workflow.invoke(initial_state)

        return {
            "summary": final_state.get("final_summary"),
            "action_items": final_state.get("action_items", {}).get("actions", []),
            "risks_and_issues": final_state.get("risks_and_issues", {})
        }

    def ask_question(self, document_text: str, question: str):
        """
        Answers a specific question based on the full document text.
        """
        from .agents import get_qa_agent
        qa_agent = get_qa_agent()
        
        # In a larger system, we'd use RAG here. 
        # For now, we pass the full text if it's within limits or a summary.
        response = qa_agent.invoke({
            "document_context": document_text,
            "question": question
        })
        return response.content
