import streamlit as st
import requests
import os

st.set_page_config(layout="wide")

st.title("AI-Agentic-RAG-Orchestrator")
st.write("Upload a long, unstructured document to extract a summary, action items, and risks/open issues.")

uploaded_file = st.file_uploader("Choose a document (.txt)", type="txt")

if uploaded_file is not None:
    st.write("---")
    st.info(f"Processing `{uploaded_file.name}`...")

    # Backend endpoint
    backend_url = "http://127.0.0.1:8000/process-document/"

    with st.spinner("The AI agents are analyzing the document. This may take a moment..."):
        try:
            files = {"file": (uploaded_file.name, uploaded_file, "text/plain")}
            response = requests.post(backend_url, files=files, timeout=600)

            if response.status_code == 200:
                st.success("Document processed successfully!")
                result = response.json()

                st.subheader("📄 Context-Aware Summary")
                st.markdown(result.get("summary", "No summary available."))

                st.subheader("✅ Action Items & Dependencies")
                actions = result.get("action_items", [])
                if actions:
                    for i, action in enumerate(actions):
                        with st.expander(f"{i+1}. {action.get('task')}", expanded=True):
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.markdown(f"**Owner:** {action.get('owner')}")
                            with col2:
                                st.markdown(f"**Deadline:** {action.get('deadline')}")
                            with col3:
                                st.markdown(f"**Priority:** {action.get('priority')}")
                            
                            if action.get('dependencies'):
                                st.markdown(f"**Dependencies:** {', '.join(action.get('dependencies'))}")
                else:
                    st.write("No action items found.")

                st.subheader("⚠️ Risks & Deep Insights")
                risks_data = result.get("risks_and_issues", {})
                
                if risks_data:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("### 🔥 Risks")
                        for r in risks_data.get("risks", []):
                            st.markdown(f"- {r}")
                        
                        st.markdown("### 💡 Assumptions")
                        for a in risks_data.get("assumptions", []):
                            st.markdown(f"- {a}")

                    with col2:
                        st.markdown("### ❓ Open Questions")
                        for q in risks_data.get("open_questions", []):
                            st.markdown(f"- {q}")
                            
                        st.markdown("### 🔍 Missing Data")
                        for m in risks_data.get("missing_data", []):
                            st.markdown(f"- {m}")
                else:
                    st.write("No risks or open issues found.")

                # --- NEW Q&A SECTION ---
                st.write("---")
                st.subheader("💬 Ask Your Document")
                st.write("Have a specific question? Ask our AI agents below.")
                
                user_question = st.text_input("Enter your question here:", placeholder="e.g., What is the launch date? Who is David?")
                
                if user_question:
                    with st.spinner("Analyzing document to find your answer..."):
                        try:
                            # We send the original text or summary as context
                            # For better performance on long docs, we'd use RAG here.
                            # For the hackathon MVP, we use the uploaded file text.
                            uploaded_file.seek(0)
                            full_text = uploaded_file.read().decode("utf-8")
                            
                            ask_url = "http://127.0.0.1:8000/ask/"
                            payload = {
                                "document_text": full_text,
                                "question": user_question
                            }
                            qa_response = requests.post(ask_url, json=payload, timeout=60)
                            
                            if qa_response.status_code == 200:
                                answer = qa_response.json().get("answer")
                                st.success("Found an answer!")
                                st.info(f"**Answer:** {answer}")
                            else:
                                st.error(f"Error getting answer: {qa_response.text}")
                                
                        except Exception as e:
                            st.error(f"Failed to connect to Q&A service: {e}")

            else:
                st.error(f"An error occurred: {response.text}")

        except requests.exceptions.RequestException as e:
            st.error(f"Could not connect to the backend. Please ensure the backend is running. Error: {e}")
