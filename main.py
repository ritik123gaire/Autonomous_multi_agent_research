import os
import operator
import sys
import asyncio
from typing import Annotated, List, TypedDict, Dict
from datetime import datetime

# --- THIRD PARTY IMPORTS ---
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import google.generativeai as genai

# LangChain Imports
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from tavily import TavilyClient

# LangGraph Imports
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# PDF Imports
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from bs4 import BeautifulSoup
import markdown

# --- CONFIGURATION ---
load_dotenv()

# --- 1. DYNAMIC LLM SETUP ---
def get_llm():
    """Prompts user to select LLM backend, then dynamically lists Google models if selected."""
    print("\n" + "="*50)
    print("🤖 SELECT YOUR AI BRAIN")
    print("="*50)
    print("1. OpenAI GPT-4o (Cost: $$$ | Logic: Excellent)")
    print("2. Google Gemini (Cost: FREE | Logic: Very Good)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()

    # --- OPTION 1: OPENAI ---
    if choice == "1":
        if not os.getenv("OPENAI_API_KEY"):
            print("❌ Error: OPENAI_API_KEY not found in .env")
            sys.exit(1)
        print(">> Selected: OpenAI GPT-4o")
        return ChatOpenAI(model="gpt-4o", temperature=0)

    # --- OPTION 2: GOOGLE GEMINI (DYNAMIC) ---
    elif choice == "2":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("❌ Error: GOOGLE_API_KEY not found in .env")
            sys.exit(1)
            
        print("\n🔄 Fetching available Gemini models...")
        genai.configure(api_key=api_key)
        
        # Get list of models that support 'generateContent'
        available_models = []
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    name = m.name.replace('models/', '')
                    available_models.append(name)
        except Exception as e:
            print(f"❌ Error fetching models: {e}")
            sys.exit(1)

        if not available_models:
            print("❌ No compatible chat models found for this API key.")
            sys.exit(1)

        available_models.sort()
        print("\n📋 AVAILABLE MODELS:")
        for i, model_name in enumerate(available_models, 1):
            print(f"{i}. {model_name}")

        model_idx = input(f"\nSelect a model (1-{len(available_models)}): ").strip()
        
        try:
            selected_model = available_models[int(model_idx) - 1]
        except (ValueError, IndexError):
            print("❌ Invalid selection. Defaulting to 'gemini-1.5-flash'.")
            selected_model = "gemini-1.5-flash"

        print(f">> Selected: {selected_model}")
        return ChatGoogleGenerativeAI(
            model=selected_model,
            temperature=0,
            safety_settings={
                "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
                "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
                "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
            }
        )
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)

# Initialize Global Clients
llm = get_llm()
tavily_key = os.getenv("TAVILY_API_KEY")
if not tavily_key:
    print("❌ Error: TAVILY_API_KEY not found in .env")
    sys.exit(1)
tavily_client = TavilyClient(api_key=tavily_key)


# --- 2. ADVANCED STATE ---
class ResearchState(TypedDict):
    task: str
    plan: List[str]
    notes: List[str]
    source_map: Dict[str, str]
    draft: str
    critique: str
    revision_number: int
    max_revisions: int
    messages: Annotated[List[BaseMessage], operator.add]


# --- 3. ASYNC SEARCH HELPER ---
async def perform_search_async(query: str):
    try:
        return await asyncio.to_thread(
            tavily_client.search,
            query=query,
            max_results=3,
            include_raw_content=False
        )
    except Exception as e:
        print(f" ⚠️ Error searching '{query}': {e}")
        return None


# --- 4. NODE DEFINITIONS ---

# A. PLANNER
class Plan(BaseModel):
    steps: List[str] = Field(description="3-5 highly specific search queries.")

async def planner_node(state: ResearchState):
    print("\n--- 🧠 PLANNER: Strategizing ---")
    context = ""
    if state.get('critique'):
        context = f"PREVIOUS ATTEMPT FAILED. Critique: {state['critique']}. ADJUST SEARCH STRATEGY."
    
    messages = [
        SystemMessage(content="You are a Senior Research Lead. Break the topic into specific search queries. " + context),
        HumanMessage(content=state['task'])
    ]
    response = await llm.with_structured_output(Plan).ainvoke(messages)
    print(f" 📋 Plan: {response.steps}")
    return {"plan": response.steps}

# B. RESEARCHER
async def researcher_node(state: ResearchState):
    print("\n--- 🕵️ RESEARCHER: Parallel Execution ---")
    queries = state['plan']
    existing_notes = state.get('notes', [])
    source_map = state.get('source_map', {})

    print(f" 🚀 Launching {len(queries)} search agents...")
    search_tasks = [perform_search_async(q) for q in queries]
    results = await asyncio.gather(*search_tasks)

    new_notes = []
    source_count = len(source_map) + 1

    for res in results:
        if not res or 'results' not in res:
            continue
        for item in res['results']:
            source_id = f"[{source_count}]"
            source_map[source_id] = item['url']
            note = f"Source {source_id}: {item['content']}"
            new_notes.append(note)
            source_count += 1
    
    print(f" ✅ Gathered {len(new_notes)} new data points.")
    
    all_notes_text = "\n\n".join(existing_notes + new_notes)
    
    # Simple truncation - in production use a token counter
    if len(all_notes_text) > 40000: 
        print(" ⚠️ Context large. Truncating...")
        all_notes_text = all_notes_text[:40000] + "...(truncated)"

    prompt = f"""
    You are a Technical Writer. Write a detailed research report based ONLY on the provided notes.
    
    RULES:
    1. You MUST cite sources using the provided IDs like [1], [2].
    2. Do not invent information.
    3. If previous draft exists, merge and improve it.
    4. Use Markdown formatting.
    
    USER TOPIC: {state['task']}
    AVAILABLE NOTES: {all_notes_text}
    CURRENT DRAFT: {state.get('draft', '')}
    """
    
    messages = [HumanMessage(content=prompt)]
    response = await llm.ainvoke(messages)
    
    return {
        "draft": response.content,
        "notes": existing_notes + new_notes,
        "source_map": source_map,
        "revision_number": state.get("revision_number", 0) + 1
    }

# C. REVIEWER
async def reviewer_node(state: ResearchState):
    print("\n--- 🧐 REVIEWER: Quality Control ---")
    messages = [
        SystemMessage(content="You are a strict Editor. Check the draft for completeness and citations."),
        HumanMessage(content=f"""
        Task: {state['task']}
        Draft: {state['draft']}
        
        1. Does it answer the user's task? 
        2. Are there citations like [1]?
        
        If perfect, output 'FINISH'.
        If missing information, output 'RETRY: <specific missing info>'.
        If citations missing, output 'RETRY: Add citations'.
        """)
    ]
    response = await llm.ainvoke(messages)
    critique = response.content
    print(f" 📝 Verdict: {critique[:50]}...")
    return {"critique": critique}

# D. PUBLISHER
async def publisher_node(state: ResearchState):
    print("\n--- 📰 PUBLISHER: Final Polish ---")
    draft = state['draft']
    sources = state['source_map']
    
    reference_section = "\n\n## References\n"
    for sid, url in sources.items():
        reference_section += f"* **{sid}**: {url}\n"
    
    final_report = draft + reference_section
    return {"draft": final_report}

# E. HUMAN APPROVAL
def human_approval_node(state: ResearchState):
    pass 

# --- 5. LOGIC & ROUTING ---
def should_continue(state: ResearchState):
    critique = state['critique']
    rev = state['revision_number']
    max_rev = state.get('max_revisions', 3)

    if rev >= max_rev:
        print(" 🛑 Budget Reached. Forcing Finish.")
        return "human_approval"
    
    if "FINISH" in critique.upper():
        return "human_approval"
    
    return "planner"


# --- 6. GRAPH BUILD ---
builder = StateGraph(ResearchState)

builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)
builder.add_node("reviewer", reviewer_node)
builder.add_node("human_approval", human_approval_node)
builder.add_node("publisher", publisher_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "researcher")
builder.add_edge("researcher", "reviewer")
builder.add_conditional_edges("reviewer", should_continue, {"planner": "planner", "human_approval": "human_approval"})
builder.add_edge("human_approval", "publisher")
builder.add_edge("publisher", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory, interrupt_before=["human_approval"])


# --- 7. ROBUST PDF GEN ---
def generate_pdf(content: str, filename: str):
    """Generates PDF by converting Markdown -> HTML -> ReportLab."""
    try:
        doc = SimpleDocTemplate(filename, pagesize=letter)
        styles = getSampleStyleSheet()
        
        # Custom Styles
        styles.add(ParagraphStyle(name='Justify', parent=styles['Normal'], alignment=TA_JUSTIFY, spaceAfter=6))
        styles.add(ParagraphStyle(name='Quote', parent=styles['Italic'], leftIndent=20, spaceAfter=6))
        
        # 1. Convert Markdown to HTML
        html_text = markdown.markdown(content)
        soup = BeautifulSoup(html_text, 'html.parser')
        
        story = []

        # 2. Map HTML to ReportLab
        for element in soup.find_all(recursive=False):
            tag = element.name
            text = element.get_text().strip()
            
            if not text and tag != 'hr': # Skip empty elements unless it's a break
                continue

            try:
                if tag == 'h1':
                    story.append(Paragraph(text, styles['Heading1']))
                    story.append(Spacer(1, 12))
                elif tag == 'h2':
                    story.append(Paragraph(text, styles['Heading2']))
                    story.append(Spacer(1, 10))
                elif tag == 'h3':
                    story.append(Paragraph(text, styles['Heading3']))
                    story.append(Spacer(1, 8))
                elif tag == 'p':
                    # Use decode_contents to keep inline bold/italic if simple
                    clean_text = element.decode_contents() 
                    story.append(Paragraph(clean_text, styles['Justify']))
                    story.append(Spacer(1, 6))
                elif tag == 'ul':
                    list_items = [ListItem(Paragraph(li.get_text(), styles['Normal']), bulletColor='black', value='circle') for li in element.find_all('li')]
                    story.append(ListFlowable(list_items, bulletType='bullet', start='circle', leftIndent=20))
                    story.append(Spacer(1, 6))
                elif tag == 'ol':
                    list_items = [ListItem(Paragraph(li.get_text(), styles['Normal']), value=str(i)) for i, li in enumerate(element.find_all('li'), 1)]
                    story.append(ListFlowable(list_items, bulletType='1', start='1', leftIndent=20))
                    story.append(Spacer(1, 6))
                elif tag == 'blockquote':
                    story.append(Paragraph(text, styles['Quote']))
                    story.append(Spacer(1, 6))
            except Exception as inner_e:
                print(f"⚠️ Skipping element <{tag}> due to error: {inner_e}")
                continue

        doc.build(story)
        print(f"✅ PDF Generated: {filename}")
        return True
    except Exception as e:
        print(f"❌ PDF Critical Error: {e}")
        return False


# --- 8. MAIN EXECUTION ---
async def main():
    print("\n" + "="*50)
    print("🚀 ADVANCED AUTONOMOUS RESEARCHER v3.0")
    print("="*50)
    
    task = input("Enter Topic: ")
    thread_id = "thread-1"
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "task": task,
        "max_revisions": 3,
        "revision_number": 0,
        "notes": [],
        "source_map": {}
    }

    # Run until interrupt (Human Approval)
    async for event in graph.astream(initial_state, config):
        pass
    
    # Fetch state to show draft
    state = await graph.aget_state(config)
    
    if not state.values:
        print("❌ Error: No state returned.")
        return

    print("\n" + "="*50)
    print("📄 DRAFT FOR REVIEW:")
    print("="*50)
    print(state.values.get('draft', "No draft created."))
    print("="*50)
    
    approval = input("\nApprove? (y/n): ")
    
    if approval.lower() == 'y':
        # Continue execution (Publisher Node)
        async for event in graph.astream(None, config):
            pass
        
        # Get final state
        final_state = await graph.aget_state(config)
        final_draft = final_state.values['draft']
        
        fname = f"report_{datetime.now().strftime('%H%M%S')}.pdf"
        generate_pdf(final_draft, fname)
    else:
        print("❌ Rejected.")

if __name__ == "__main__":
    asyncio.run(main())