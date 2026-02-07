import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import List

# Load environment variables
load_dotenv()

# Import for Cerebras
try:
    from langchain_cerebras import ChatCerebras
except ImportError:
    raise ImportError(
        "Cerebras SDK not found. Please install it with `pip install langchain-cerebras`"
    )

# Initialize the LLM from Cerebras
def get_llm():
    """Initializes and returns the Cerebras LLM."""
    api_key = os.getenv("CEREBRAS_API_KEY")
    if not api_key:
        raise ValueError("CEREBRAS_API_KEY not found in environment variables.")
    
    return ChatCerebras(
        model="llama3.1-8b",
        cerebras_api_key=api_key,
        max_tokens=2048,
        temperature=0.2,
    )

# 1. Summary Agent
def get_summary_agent():
    """
    Returns a chain that generates a context-preserving summary.
    """
    prompt = ChatPromptTemplate.from_template(
        """
        You are a Deep Document Intelligence Agent. Your goal is to provide a concise yet comprehensive summary of the provided text.
        
        CRITICAL GUIDELINES:
        1. PRESERVE INTENT: Why was this document written? What is the core objective?
        2. CAPTURE CONSTRAINTS: Identify any limitations, rules, or boundaries mentioned.
        3. EXTRACT DECISIONS: Highlight every key decision made or agreed upon.
        4. DYNAMIC MEMORY: Integrate information from the previous running summary smoothly.

        Current Text Chunk:
        ---
        {document_chunk}
        ---
        
        Previous Context (Running Summary):
        ---
        {running_summary}
        ---

        Return an updated, cohesive summary that incorporates new information without losing old context.
        """
    )
    return prompt | get_llm()

# 2. Action & Dependency Agent
class ActionItem(BaseModel):
    task: str = Field(description="The specific action item or task to be completed.")
    owner: str = Field(description="The person or team responsible for the task. 'None' if not specified.")
    deadline: str = Field(description="The deadline for the task. Use ISO format if possible, else text. 'None' if not specified.")
    dependencies: List[str] = Field(description="A list of tasks or conditions that must be met before this task can start.")
    priority: str = Field(description="Inferred priority (High, Medium, Low) based on language used.")

class ActionItemList(BaseModel):
    actions: List[ActionItem]

def get_action_agent():
    """
    Returns a chain that extracts structured action items with dependencies.
    """
    parser = JsonOutputParser(pydantic_object=ActionItemList)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a Project Management Specialist. Analyze the document to find every actionable task. "
         "Be precise. Look for verbs denoting action. Identify owners and deadlines clearly. "
         "Map dependencies between tasks to ensure a logical workflow. "
         "Output must be valid JSON matching the schema."
        ),
        ("human", 
         "Format Instructions:\n{format_instructions}\n\n"
         "Document Content:\n\n{document_context}"
        )
    ]).partial(format_instructions=parser.get_format_instructions())

    return prompt | get_llm() | parser

# 3. Risk & Open-Issues Agent
class RiskAndIssues(BaseModel):
    risks: List[str] = Field(description="Potential negative outcomes or threats to project success.")
    open_questions: List[str] = Field(description="Directly stated questions or gaps in information.")
    assumptions: List[str] = Field(description="Unverified premises that the document seems to rely on.")
    missing_data: List[str] = Field(description="Explicitly mentioned data points or documents that are unavailable.")

def get_risk_agent():
    """
    Returns a chain that extracts risks, open items, assumptions, and missing data.
    """
    parser = JsonOutputParser(pydantic_object=RiskAndIssues)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a Strategic Risk Analyst. Read the document to find what is NOT explicitly resolved. "
         "Identify potential pitfalls (Risks), unknowns (Open Questions), things taken for granted (Assumptions), "
         "and missing information (Missing Data). "
         "Output must be valid JSON matching the schema."
        ),
        ("human",
         "Format Instructions:\n{format_instructions}\n\n"
         "Document Content:\n\n{document_context}"
        )
    ]).partial(format_instructions=parser.get_format_instructions())

    return prompt | get_llm() | parser

# 4. Q&A Agent
def get_qa_agent():
    """
    Returns a chain that answers questions based on document context.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an intelligent assistant answering questions based on the provided document context. "
         "If the answer is not in the context, say that you don't know. Do not make up facts."
        ),
        ("human",
         "Context:\n{document_context}\n\nQuestion: {question}"
        )
    ])
    return prompt | get_llm()
