import os
import ssl
import sys
import streamlit as st
from typing import Dict, Any
from google import genai
from google.genai.errors import APIError
import httpx

original_httpx_init = httpx.Client.__init__

def unverified_httpx_init(self, *args, **kwargs):
    kwargs['verify'] = False
    original_httpx_init(self, *args, **kwargs)

httpx.Client.__init__ = unverified_httpx_init
ssl._create_default_https_context = ssl._create_unverified_context

class RecipePipelineState:
    """Manages data passed between agents and captures live terminal logs."""
    def __init__(self, goals_prompt: str):
        self.data: Dict[str, Any] = {
            "user_preferences": goals_prompt,
            "meal_plan": "",
            "recipes_raw": "",
            "grocery_list_raw": "",
            "final_optimized_package": "",
        }
        
    def log(self, message: str, progress_bar, progress_val: int):
        """Updates the Streamlit UI status text and progress bar actively."""
        st.toast(message, icon="🤖")
        progress_bar.progress(progress_val, text=message)

class AgentNutritionist:
    def execute(self, state: RecipePipelineState, client: genai.Client, model_id: str) -> None:
        prompt = f"""
        You are an expert Clinical Nutritionist. Create a healthy meal plan blueprint 
        (naming breakfast, lunch, and dinner) that strictly satisfies the user's preferences. 
        Focus strictly on macro balances and caloric alignment. Do not provide detailed cooking instructions yet.
        
        User Requirements: {state.data['user_preferences']}
        """
        response = client.models.generate_content(model=model_id, contents=prompt)
        state.data["meal_plan"] = response.text.strip()

class AgentChefRecipeMaster:
    def execute(self, state: RecipePipelineState, client: genai.Client, model_id: str) -> None:
        prompt = f"""
        You are a Michelin Star Chef. Read the following meal plan blueprint and generate 
        precise step-by-step recipes for each suggested meal. Ensure you explicitly list 
        every required ingredient with exact metric measurements.
        
        Meal Plan Blueprint:
        {state.data['meal_plan']}
        """
        response = client.models.generate_content(model=model_id, contents=prompt)
        state.data["recipes_raw"] = response.text.strip()

class AgentSmartGrocer:
    def execute(self, state: RecipePipelineState, client: genai.Client, model_id: str) -> None:
        prompt = f"""
        You are an Efficient Grocery Shopper. Scan the raw recipes provided below. Extract, consolidate, 
        and aggregate all required ingredients into a single unified shopping list organized by supermarket aisle 
        (e.g., Produce, Meat/Proteins, Pantry). Combine duplicates (e.g., if two recipes require 100g onions, list Onions: 200g).
        
        Recipes:
        {state.data['recipes_raw']}
        """
        response = client.models.generate_content(model=model_id, contents=prompt)
        state.data["grocery_list_raw"] = response.text.strip()

class AgentBudgetOptimizer:
    def execute(self, state: RecipePipelineState, client: genai.Client, model_id: str) -> None:
        prompt = f"""
        You are a Budget Optimization Expert. Review the consolidated grocery list alongside the original recipes.
        Generate a final comprehensive response bundle containing:
        1. Estimated budget tiers (Economy vs Premium)
        2. A consolidated Markdown Smart Grocery List organized by aisle.
        3. Cost-saving bulk purchase suggestions or smart ingredient substitutions.
        
        Consolidated Grocery Data:
        {state.data['grocery_list_raw']}
        
        Recipe Source:
        {state.data['recipes_raw']}
        """
        response = client.models.generate_content(model=model_id, contents=prompt)
        state.data["final_optimized_package"] = response.text.strip()

class RecipePlannerCoordinator:
    def __init__(self):
        self.agents = [
            ("Agent 1 (Nutritionist) drafting structured meal plans...", AgentNutritionist(), 25),
            ("Agent 2 (Chef) expanding menus into granular recipes...", AgentChefRecipeMaster(), 50),
            ("Agent 3 (Smart Grocer) compiling shopping items...", AgentSmartGrocer(), 75),
            ("Agent 4 (Budget Expert) finalizing optimizing strategies...", AgentBudgetOptimizer(), 90)
        ]
        
    def run_pipeline(self, user_prompt: str, client: genai.Client, model_id: str, progress_bar) -> RecipePipelineState:
        state = RecipePipelineState(user_prompt)
        
        for message, agent, progress_val in self.agents:
            state.log(message, progress_bar, progress_val)
            try:
                agent.execute(state, client, model_id)
            except APIError as api_err:
                progress_bar.progress(100, text="Execution failed.")
                state.data["final_optimized_package"] = f"Pipeline execution halted due to API Error: {api_err}"
                return state
                
        progress_bar.progress(100, text="All agents successfully completed processing!")
        return state

st.set_page_config(page_title="Multi-Agent Smart Planner", page_icon="🥗", layout="wide")

st.title("🥗 Multi-Agent Smart Recipe Planner & Shopper")
st.caption("An enterprise assignment prototype showing asynchronous linear data routing with 4 specialized agents.")

with st.sidebar:
    st.header("🔑 System Credentials")
    default_key = os.environ.get("GEMINI_API_KEY", "")
    api_key_input = st.text_input("Gemini API Key", value=default_key, type="password")    
    st.header("⚙️ Agent Engine Settings")
    selected_model = st.selectbox(
        "LLM Core Engine", 
        ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    )

    
    st.divider()
    st.markdown("### System Architecture")
    st.info("1. Nutritionist (Blueprint)\n2. Michelin Chef (Recipes)\n3. Smart Grocer (Deduplication)\n4. Budget Specialist (Pricing)")

if not api_key_input:
    st.warning("⚠️ Please provide a Gemini API Key in the left sidebar configuration panel to execute the system.")
else:
    client_instance = genai.Client(api_key=api_key_input)
    
    st.subheader("📋 Define Dietary Constraints & Goals")
    
    with st.form("agent_input_form"):
        user_text = st.text_area(
            "What would you like the multi-agent system to plan?", 
            value="High-protein, low-carb meal plan for 2 days. Strict budget under $40, no seafood.",
            height=80
        )
        submit_btn = st.form_submit_button("Launch Multi-Agent Pipeline", type="primary")

    if submit_btn:
        progress_ui = st.progress(0, text="Spawning Orchestration Worker Thread...")
        
        coordinator = RecipePlannerCoordinator()
        final_state = coordinator.run_pipeline(user_text, client_instance, selected_model, progress_ui)
        
        st.success("✅ Execution complete! Review agent outputs below:")
        tab1, tab2, tab3 = st.tabs(["🛒 Grocery & Budget (Agent 4)", "🍳 Raw Recipes (Agent 2)", "🥗 Nutrition Blueprint (Agent 1)"])
        
        with tab1:
            st.markdown("### Optimized Final Output Package")
            st.markdown(final_state.data["final_optimized_package"])
            
        with tab2:
            st.markdown("### Structural Recipe Output")
            st.code(final_state.data["recipes_raw"], language="markdown")
            
        with tab3:
            st.markdown("### Caloric Baseline Plan")
            st.markdown(final_state.data["meal_plan"])
