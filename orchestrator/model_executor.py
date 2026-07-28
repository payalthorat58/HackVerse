import os
import json
import requests
import ollama
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from datetime import datetime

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
# Capture any textual output produced by the model (printed to terminal)
model_text_output = ""


def log(msg: str):
    """Print and capture runtime textual output for inclusion in the JSON summary."""
    global model_text_output
    try:
        text = str(msg)
    except Exception:
        text = repr(msg)
    print(text)
    if model_text_output:
        model_text_output += "\n" + text
    else:
        model_text_output = text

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

            download_url = result.get("path")

            if download_url:
                ppt = requests.get(download_url)

                output_file = os.path.join(
                    "outputs",
                    "presentation.pptx"
                )

                with open(output_file, "wb") as f:
                    f.write(ppt.content)

                log("Presentation downloaded successfully!")
                log(f"Saved at: {output_file}")

            if "presentation_id" in result:
                log("Presentation ID: " + str(result["presentation_id"]))

            if "edit_path" in result:
                log("Edit URL: " + str(result["edit_path"]))

            if "credits_consumed" in result:
                log("Credits Consumed: " + str(result["credits_consumed"]))

        elif response.status_code in [401, 402, 403, 429]:

            log("Presenton API exhausted or access denied.")

        else:

            log("Presenton API Error")
            log("Status Code: " + str(response.status_code))
            log(response.text)

    except requests.exceptions.RequestException:

        log("Unable to connect to Presenton API.")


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

        log("Image generated successfully!")
        log(f"Saved at: {output_file}")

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
            log("Hugging Face API exhausted or access denied.")

        else:

            log("Image generation failed.")
            log(e)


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

        got = response["message"].get("content", "")
        if got:
            if model_text_output:
                model_text_output += "\n" + got
            else:
                model_text_output = got

        log("\n===== MODEL OUTPUT =====\n")
        log(got)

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

        got = response["message"].get("content", "")
        if got:
            if model_text_output:
                model_text_output += "\n" + got
            else:
                model_text_output = got

        log("\n===== MODEL OUTPUT =====\n")
        log(got)

    except Exception:

        print("Unable to connect to Ollama. Make sure Ollama is running.")


# =====================================================
# UNKNOWN MODEL
# =====================================================

else:

    print(f"Unsupported model: {model}")
# ---------------------------------
# Write JSON summary of the run (outside of `outputs`)
# ---------------------------------
try:
    # collect any files produced in the outputs directory
    generated_files = []
    for root, dirs, files in os.walk("outputs"):
        for fname in files:
            rel_path = os.path.join(root, fname)
            generated_files.append(rel_path)

    result = {
        "optimized_prompt": prompt,
        "selected_model": model,
        "task_style": prompt_data.get("task_style", "creative"),
        "temperature_used": prompt_data.get("temperature_used", 0.9),
        "generated_output": {
            "type": "file",
            "files": generated_files,
            "text": model_text_output
        }
    }

    # place the JSON outside of the outputs folder (repo root)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    output_json = os.path.join(repo_root, "generated_result.json")

    # avoid overwriting an existing generated_result.json
    if os.path.exists(output_json):
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        output_json = os.path.join(repo_root, f"generated_result_{timestamp}.json")

    with open(output_json, "w", encoding="utf-8") as jf:
        json.dump(result, jf, ensure_ascii=False, indent=2)

    log(f"Run summary written to: {output_json}")
except Exception as e:
    log("Failed to write run summary: " + str(e))