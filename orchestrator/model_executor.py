import os
import json
import requests
import ollama
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# ---------------------------------
# Load Environment Variables
# ---------------------------------
load_dotenv()

os.makedirs("outputs", exist_ok=True)

# ---------------------------------
# Load Selected Model
# ---------------------------------
with open("selected_model.json", "r") as f:
    selection = json.load(f)

# ---------------------------------
# Load Optimized Prompt
# ---------------------------------
with open("optimized_prompt.json", "r") as f:
    prompt_data = json.load(f)

prompt = prompt_data["optimized_prompt"]
requirements = prompt_data.get("requirements", {})

model = selection["selected_model"]["name"]

print(f"\nExecuting model: {model}\n")

# =====================================================
# PRESENTON
# =====================================================

if model == "presenton":

    API_TOKEN = os.getenv("PRESENTON_API_KEY")

    if not API_TOKEN:
        raise ValueError("PRESENTON_API_KEY not found in .env")

    url = "https://api.presenton.ai/api/v3/presentation/generate"

    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }

    slides = requirements.get("slides", 6)

    payload = {
        "content": prompt,
        "n_slides": slides,
        "language": "English",
        "standard_template": "dynamic"
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=120
        )

        if response.status_code == 200:

            result = response.json()

            download_url = result["path"]

            ppt = requests.get(download_url)

            output_file = os.path.join(
                "outputs",
                "presentation.pptx"
            )

            with open(output_file, "wb") as f:
                f.write(ppt.content)

            print("Presentation downloaded successfully!")
            print(f"Saved at: {output_file}")

            if "presentation_id" in result:
                print("Presentation ID:", result["presentation_id"])

            if "edit_path" in result:
                print("Edit URL:", result["edit_path"])

            if "credits_consumed" in result:
                print("Credits Consumed:", result["credits_consumed"])

        elif response.status_code in [401, 402, 403, 429]:

            print("Presenton API exhausted or access denied.")

        else:

            print("Presenton API Error")
            print("Status Code:", response.status_code)
            print(response.text)

    except requests.exceptions.RequestException:

        print("Unable to connect to Presenton API.")


# =====================================================
# FLUX
# =====================================================

elif model == "black-forest-labs/FLUX.1-dev":

    HF_TOKEN = os.getenv("HF_TOKEN")

    if not HF_TOKEN:
        raise ValueError("HF_TOKEN not found in .env")

    try:

        client = InferenceClient(
            provider="fal-ai",
            api_key=HF_TOKEN
        )

        image = client.text_to_image(
            prompt,
            model="black-forest-labs/FLUX.1-dev"
        )

        output_file = os.path.join(
            "outputs",
            "generated_image.png"
        )

        image.save(output_file)

        print("Image generated successfully!")
        print(f"Saved at: {output_file}")

    except Exception as e:

        message = str(e).lower()

        if (
            "quota" in message or
            "credit" in message or
            "rate limit" in message or
            "429" in message or
            "402" in message or
            "unauthorized" in message or
            "payment" in message
        ):

            print("Hugging Face API exhausted or access denied.")

        else:

            print("Image generation failed.")
            print(e)


# =====================================================
# GRANITE 4.1 3B
# =====================================================

elif model == "granite4.1:3b":

    try:

        response = ollama.chat(
            model="granite4.1:3b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        print("\n===== MODEL OUTPUT =====\n")
        print(response["message"]["content"])

    except Exception:

        print("Unable to connect to Ollama. Make sure Ollama is running.")


# =====================================================
# GRANITE 3.1 MoE
# =====================================================

elif model == "granite3.1-moe:3b":

    try:

        response = ollama.chat(
            model="granite3.1-moe:3b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        print("\n===== MODEL OUTPUT =====\n")
        print(response["message"]["content"])

    except Exception:

        print("Unable to connect to Ollama. Make sure Ollama is running.")


# =====================================================
# UNKNOWN MODEL
# =====================================================

else:

    print(f"Unsupported model: {model}")
# ---------------------------------
# Write JSON summary of the run
# ---------------------------------
try:
    generated_files = []
    possible_files = [
        os.path.join("outputs", "generated_image.png"),
        os.path.join("outputs", "presentation.pptx")
    ]
    for p in possible_files:
        if os.path.exists(p):
            generated_files.append(p)

    result = {
        "optimized_prompt": prompt,
        "selected_model": model,
        "task_style": prompt_data.get("task_style", "creative"),
        "temperature_used": prompt_data.get("temperature_used", 0.9),
        "generated_output": {
            "type": "file",
            "files": generated_files
        }
    }

    output_json = os.path.join("outputs", "generated_result.json")
    with open(output_json, "w", encoding="utf-8") as jf:
        json.dump(result, jf, ensure_ascii=False, indent=2)

    print(f"Run summary written to: {output_json}")
except Exception as e:
    print("Failed to write run summary:", str(e))