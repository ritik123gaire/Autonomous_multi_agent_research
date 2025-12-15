import os
import google.generativeai as genai
from dotenv import load_dotenv

# 1. Load your key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ Error: GOOGLE_API_KEY not found in .env")
else:
    print(f"✅ Key found: {api_key[:5]}... (checking access now)")
    
    # 2. Configure the client
    genai.configure(api_key=api_key)

    print("\n🔍 SCANNING FOR AVAILABLE MODELS...")
    try:
        found_any = False
        for m in genai.list_models():
            # We only care about models that can "generateContent" (Chat models)
            if 'generateContent' in m.supported_generation_methods:
                print(f"   - {m.name}")
                found_any = True
        
        if not found_any:
            print("\n❌ No chat models found. You might need to enable the 'Generative Language API' in Google Cloud Console.")
        else:
            print("\n✅ Success! Use one of the names above in your main.py (remove 'models/' prefix).")

    except Exception as e:
        print(f"\n❌ CONNECTION ERROR: {e}")