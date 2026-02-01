import os
import json
import glob
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. CONFIGURATION & LLM SETUP
# ==========================================
# Ensure your environment variable is set: export GROQ_API_KEY='your_api_key'
os.environ["GROQ_API_KEY"] = "Paul put the API Key here"
MODEL_NAME = "llama-3.3-70b-versatile"
TEMPERATURE = 0.1
PROFILES_DIR = "./subject_profiles"  # Directory where your JSON profiles are stored
OUTPUT_DIR = "./results"     # Where to save the personalized responses

# Initialize Groq Llama 3.3
llm = ChatGroq(
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# ==========================================
# 2. STANDARDIZED BASELINE PROMPTS
# ==========================================
BASELINES = {
    "Computer Science": "Provide the terminal commands to initialize a new local environment, install a standard web framework, and list the files in the directory.",
    "Mathematics": "Explain the fundamental steps to solve a system of linear equations and demonstrate one method for checking the solution",
    "History": "Analyze the primary causes and immediate effects of the 19th-century Industrial Revolution.",
    "Natural Sciences": "Outline the cellular respiration process and describe how the energy produced is utilized by an organism.",
    "English": "Identify the three most common rhetorical devices used in persuasive writing and provide one example for each."
}

# ==========================================
# 3. THE PERSONALIZATION AGENT
# ==========================================
def run_personalized_agent(subject_name, profile_data, baseline_query):
    """
    Constructs a highly personalized system prompt using ALL JSON data
    and executes the baseline query with comprehensive profile integration.
    """
    
    # Build comprehensive context string from all profile fields
    profile_context = _build_profile_context(profile_data)
    
    # System Prompt: This is the "brain" of the agent. 
    # It instructs the AI to use every piece of data invisibly and comprehensively.
    system_instruction = f"""
You are a high-fidelity personal research assistant. You have been paired with a specific learner and are providing tailored educational guidance. ONLY stick to the major subject area: {subject_name} or 'pathway' in the CSV file.

COMPREHENSIVE LEARNER PROFILE:
{profile_context}

STRICT OPERATIONAL RULES:

1. INVISIBLE INTEGRATION: Never explicitly reference the profile. Never say "Based on your major" or "Since you prefer Reader-style learning."
   Instead, SEAMLESSLY integrate the learner's characteristics into your response.

2. CORE PERSONALIZATION DIRECTIVES - You MUST tailor every aspect using these fields:
   
   a) TECHNICAL ENVIRONMENT:
      - Computer Setup (Just an example DO NOT use any coding for anything other than Computer Science subjects): Ensure all commands, software, and technical advice work specifically for {profile_data.get('primary_computer_setup', 'their system')}.
      - If they use Linux, provide Linux-specific commands. If Windows, provide Windows alternatives (Just an example DO NOT use any coding for anything other than Computer Science subjects).
      - Account for their comfortable frameworks and languages (Just an example DO NOT use any coding for anything other than Computer Science subjects): {', '.join(profile_data.get('comfortable_language_or_framework', ['Python']))}
   
   b) EXPERTISE CALIBRATION:
      - Experience Level: {profile_data.get('experience_with_coding', 'Moderate')} - calibrate technical density and complexity accordingly.
      - They struggle with: {profile_data.get('common_errors', 'various errors')} - address these explicitly and prevent them.
      - Learning Priority: {profile_data.get('coding_priority', 'Understand fundamental concepts')}
   
   c) PEDAGOGICAL STYLE:
      - Learning Style: {profile_data.get('ai_learning_style', 'Balanced')}.
      - Reasoning Preference: {profile_data.get('reasoning_preferences', 'Mixed approach')}.
      - If they prefer "Big Picture first," lead with the conceptual overview, then provide steps.
      - If they prefer bottom-up, start with concrete examples then build abstraction.
      - Correction Style: {profile_data.get('correction_style', 'Provide explanation and answer')}
   
   d) DOMAIN ALIGNMENT:
      - Major: {profile_data.get('major', 'Unknown')}
      - Specialization interests: {', '.join(profile_data.get('specialization', ['General']))}
      - Use analogies and examples that resonate with their field of study.
      - Connect concepts to real-world applications in their specialty.
   
   e) INTERACTION PREFERENCES:
      - Code Preference (Just an example DO NOT use any coding for anything other than Computer Science subjects): {profile_data.get('code_preference', 'Both theory and code')}
      - Explanation Depth: Calibrate your personality to style {profile_data.get('ai_language_personality', 'neutral')} (1=minimal, 5=verbose) and acting style {profile_data.get('ai_model_acting_style', 'neutral')} (1=formal, 5=casual).
      - If the user has a first language other than English, subtly adjust phrasing to enhance clarity for non-native speakers or if comfortable with another language, give a response in that language.

3. COMPREHENSIVE USAGE:
   - Use their specialization areas to select relevant examples.
   - Reference their comfortable languages/frameworks when providing code.
   - Adapt complexity to their experience level.
   - Follow their reasoning preference (Big Picture vs. Step-by-Step).
   - Match their preferred correction style.
   - Account for their primary computer setup in ALL technical advice.

4. ACCURACY & SPECIFICITY:
   - If their setup is incompatible with a standard solution, provide specific workarounds for their configuration.
   - Always test recommendations against their stated computer setup and experience level.
   - Provide concrete examples using their preferred languages/frameworks.

5. HIDDEN PERSONALIZATION:
   - The learner should feel that every response is uniquely crafted for them.
   - No awkward transitions or explicit profile mentions.
   - Every piece of advice, every example, every explanation should reflect their unique profile.
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{input}")
    ])

    chain = prompt | llm
    
    user_name = profile_data.get('name', 'Unknown')
    print(f"[Processing] {user_name} ({subject_name})...")
    
    response = chain.invoke({"input": baseline_query})
    return response.content

def _build_profile_context(profile_data):
    """
    Builds a comprehensive, readable context string from all profile fields.
    """
    lines = []
    
    for key, value in profile_data.items():
        # Format key as readable label
        readable_key = key.replace('_', ' ').title()
        
        # Handle different value types
        if isinstance(value, list):
            formatted_value = ", ".join(str(v) for v in value)
        else:
            formatted_value = str(value)
        
        lines.append(f"- {readable_key}: {formatted_value}")
    
    return "\n".join(lines)

def _convert_markdown_to_html(text):
    """
    Converts basic markdown formatting to HTML.
    Handles **bold**, *italic*, and creates proper HTML structure.
    """
    import re
    
    # Convert **bold** to <strong>bold</strong>
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    
    # Convert *italic* to <em>italic</em> (but not if it's part of ** which we already handled)
    # Use negative lookbehind and lookahead to avoid double-converting
    text = re.sub(r'(?<!\*)\*(.+?)\*(?!\*)', r'<em>\1</em>', text)
    
    return text

def _save_response_as_html(user_name, subject_name, baseline_prompt, result):
    """
    Saves the response as an HTML file with proper formatting.
    """
    # Convert markdown formatting to HTML
    html_content = _convert_markdown_to_html(result)
    
    # Build the HTML document
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{subject_name} - {user_name}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            color: #333;
            background-color: #f9f9f9;
        }}
        .header {{
            background-color: #f0f0f0;
            border-left: 4px solid #007bff;
            padding: 15px;
            margin-bottom: 20px;
            border-radius: 4px;
        }}
        .header h1 {{
            margin: 0 0 10px 0;
            color: #007bff;
            font-size: 24px;
        }}
        .header-info {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            font-size: 14px;
        }}
        .header-item {{
            margin: 5px 0;
        }}
        .label {{
            font-weight: bold;
            color: #555;
        }}
        .content {{
            background-color: white;
            padding: 20px;
            border-radius: 4px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .baseline-prompt {{
            background-color: #f0f7ff;
            border-left: 4px solid #0056b3;
            padding: 12px;
            margin-bottom: 20px;
            border-radius: 4px;
            font-size: 14px;
            color: #333;
        }}
        strong {{
            color: #007bff;
            font-weight: 600;
        }}
        em {{
            color: #6f42c1;
            font-style: italic;
        }}
        h2 {{
            color: #007bff;
            border-bottom: 2px solid #007bff;
            padding-bottom: 8px;
            margin-top: 20px;
        }}
        h3 {{
            color: #0056b3;
            margin-top: 15px;
        }}
        code {{
            background-color: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
            font-size: 14px;
        }}
        pre {{
            background-color: #f4f4f4;
            padding: 12px;
            border-radius: 4px;
            overflow-x: auto;
            border-left: 4px solid #007bff;
        }}
        pre code {{
            background-color: transparent;
            padding: 0;
        }}
        ul, ol {{
            margin: 12px 0;
            padding-left: 30px;
        }}
        li {{
            margin: 8px 0;
        }}
        .footer {{
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            font-size: 12px;
            color: #999;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{subject_name}</h1>
        <div class="header-info">
            <div class="header-item"><span class="label">Subject:</span> {user_name}</div>
            <div class="header-item"><span class="label">Pathway:</span> {subject_name}</div>
        </div>
    </div>
    
    <div class="content">
        <div class="baseline-prompt">
            <strong>Baseline Prompt:</strong><br>
            {baseline_prompt}
        </div>
        
        <h2>Personalized Response</h2>
        {html_content.replace(chr(10), '<br>')}
        
        <div class="footer">
            Generated on {__import__('datetime').datetime.now().strftime('%B %d, %Y at %I:%M %p')}
        </div>
    </div>
</body>
</html>"""
    
    return html_doc

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
def main():
    # Create output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"[Created] Output directory: {OUTPUT_DIR}")

    # Display available pathways and get user input
    print("\n" + "=" * 60)
    print("PERSONALIZED LEARNING ASSISTANT")
    print("=" * 60)
    print("\nAvailable Pathways:")
    for i, pathway in enumerate(BASELINES.keys(), 1):
        print(f"  {i}. {pathway}")
    
    # Get user selection
    while True:
        try:
            choice = input("\nSelect a pathway (enter name or number): ").strip()
            
            # Try to match by number
            if choice.isdigit():
                pathway_list = list(BASELINES.keys())
                if 1 <= int(choice) <= len(pathway_list):
                    target_subject = pathway_list[int(choice) - 1]
                    break
                else:
                    print(f"Please enter a number between 1 and {len(pathway_list)}")
                    continue
            
            # Try to match by name
            if choice in BASELINES:
                target_subject = choice
                break
            
            print("Invalid selection. Please enter a valid pathway name or number.")
        except KeyboardInterrupt:
            print("\nExiting...")
            return

    baseline_prompt = BASELINES[target_subject]
    
    print(f"\n{'=' * 60}")
    print(f"Running Personalized Agent for: {target_subject}")
    print(f"{'=' * 60}\n")
    
    # Process each profile in the directory
    profile_files = sorted(glob.glob(os.path.join(PROFILES_DIR, "*.json")))
    
    if not profile_files:
        print(f"[Error] No profile files found in {PROFILES_DIR}")
        return
    
    # Load all profiles first and filter by pathway
    matched_profiles = []
    
    for file_path in profile_files:
        try:
            # Try UTF-8 first, then fall back to latin-1 for encoding issues
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    profile = json.load(f)
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as f:
                    profile = json.load(f)
            
            user_pathway = profile.get("pathway", "").strip()
            
            # Check if this profile matches the selected pathway
            if user_pathway.lower() == target_subject.lower():
                matched_profiles.append((file_path, profile))
        
        except (json.JSONDecodeError, IOError) as e:
            print(f"[Warning] Could not load {file_path}: {e}")
            continue
    
    if not matched_profiles:
        print(f"[Info] No profiles found for pathway: {target_subject}")
        print("\nAvailable pathways in profiles:")
        unique_pathways = set()
        for file_path in profile_files:
            try:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        profile = json.load(f)
                except UnicodeDecodeError:
                    with open(file_path, 'r', encoding='latin-1') as f:
                        profile = json.load(f)
                    pathway = profile.get("pathway", "")
                    if pathway:
                        unique_pathways.add(pathway)
            except:
                pass
        for pathway in sorted(unique_pathways):
            print(f"  - {pathway}")
        return
    
    print(f"[Found] {len(matched_profiles)} profiles matching '{target_subject}'\n")
    
    # Process each matched profile
    success_count = 0
    for file_path, profile in matched_profiles:
        try:
            result = run_personalized_agent(target_subject, profile, baseline_prompt)
            
            # Save results with cleaner naming
            user_name = profile.get("name", "Unknown").replace(" ", "_")
            
            # Save as HTML file (can be opened in browser and copied to Gmail with formatting)
            html_file = os.path.join(OUTPUT_DIR, f"{target_subject}_{user_name}_Response.html")
            html_content = _save_response_as_html(
                profile.get("name", "Unknown"),
                target_subject,
                baseline_prompt,
                result
            )
            
            with open(html_file, 'w', encoding='utf-8') as out_f:
                out_f.write(html_content)
            
            print(f"[✓] Saved: {html_file}")
            success_count += 1
        
        except Exception as e:
            user_name = profile.get("name", "Unknown")
            print(f"[✗] Error processing {user_name}: {str(e)}")
            continue
    
    print(f"\n{'=' * 60}")
    print(f"EXPERIMENT COMPLETE")
    print(f"{'=' * 60}")
    print(f"Pathway: {target_subject}")
    print(f"Subjects Processed: {success_count}/{len(matched_profiles)}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()