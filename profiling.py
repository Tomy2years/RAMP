import pandas as pd
import json
import os
from langchain_groq import ChatGroq

# 1. SETUP GROQ
# Get your key at https://console.groq.com/
os.environ["GROQ_API_KEY"] = "Put the API Key Here"
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)

output_dir = "subject_profiles"
if not os.path.exists(output_dir): os.makedirs(output_dir)

def create_profiles():
    df = pd.read_csv("Ramp Research Project.csv")
    print(f"🚀 Groq-Powered Profiling for {len(df)} subjects...")

    for i, row in df.iterrows():
        # Capturing all survey data
        all_data = row.to_string()
        
        prompt = f"""
        TRANSFORM THIS RAW SURVEY DATA INTO A JSON IDENTITY.
        USE EVERY PIECE OF INFORMATION (Major, Language, AI Personality, etc.).
        
        DATA:
        {all_data}
        
        OUTPUT FORMAT (JSON ONLY):
        {{
            "name": "{row['Full Name (for research tracking only)']}",
            "email": "{row['Email Address (where we will send your results)']}",
            "major": "{row['What is your major/intended field of study? ']}",
            "full_identity_summary": "A high-density instruction manual for an AI tutor acting for this specific person. Include their correction style and reasoning preferences."
            ... other relevant fields ...
        }}
        """
        response = llm.invoke(prompt)
        
        # Cleaning the response to ensure it's valid JSON
        content = response.content.replace('```json', '').replace('```', '').strip()
        
        with open(f"{output_dir}/subj_{i+1:02d}.json", "w") as f:
            f.write(content)
        print(f"✅ Profile Created: {row['Full Name (for research tracking only)']}")

if __name__ == "__main__":
    create_profiles()