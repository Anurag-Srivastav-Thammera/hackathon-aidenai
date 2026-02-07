import os
import json
from core.orchestrator import Orchestrator
from dotenv import load_dotenv

def main():
    # 1. Setup Environment
    load_dotenv()
    if not os.getenv("CEREBRAS_API_KEY"):
        print("Error: CEREBRAS_API_KEY not found in .env file.")
        return

    # 2. Load Sample Document
    doc_path = "sample_document.txt"
    if not os.path.exists(doc_path):
        print(f"Error: {doc_path} not found.")
        return

    with open(doc_path, "r", encoding="utf-8") as f:
        document_text = f.read()

    print("="*60)
    print("🚀 AIDENAI HACKATHON 2026: MULTI-AGENT SYSTEM STARTING")
    print("="*60)
    print(f"Document Loaded: {doc_path} ({len(document_text)} characters)")
    
    # 3. Initialize Orchestrator
    orchestrator = Orchestrator()

    # 4. Process Document
    try:
        results = orchestrator.process_document(document_text)
        
        # 5. Display Results
        print("\n" + "="*60)
        print("✅ ANALYSIS COMPLETE")
        print("="*60)

        print("\n--- 📝 CONTEXT-AWARE SUMMARY ---")
        print(results.get("summary", "No summary generated."))

        print("\n--- 🛠️ ACTION ITEMS & DEPENDENCIES ---")
        actions = results.get("action_items", [])
        if actions:
            for idx, action in enumerate(actions, 1):
                print(f"{idx}. {action.get('task')}")
                print(f"   Owner: {action.get('owner')} | Deadline: {action.get('deadline')} | Priority: {action.get('priority')}")
                print(f"   Dependencies: {', '.join(action.get('dependencies', [])) if action.get('dependencies') else 'None'}")
        else:
            print("No action items found.")

        print("\n--- ⚠️ RISKS & OPEN ISSUES ---")
        risks_data = results.get("risks_and_issues", {})
        
        print(f"🔥 Risks: {', '.join(risks_data.get('risks', [])) or 'None'}")
        print(f"❓ Open Questions: {', '.join(risks_data.get('open_questions', [])) or 'None'}")
        print(f"💡 Assumptions: {', '.join(risks_data.get('assumptions', [])) or 'None'}")
        print(f"🔍 Missing Data: {', '.join(risks_data.get('missing_data', [])) or 'None'}")

        # 6. Save to JSON for Hackathon submission requirement
        output_file = "analysis_results.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        print(f"\n[INFO] Full results saved to {output_file}")

    except Exception as e:
        print(f"\n❌ An error occurred during processing: {e}")

if __name__ == "__main__":
    main()
