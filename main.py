
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from google import genai

# Load private API settings from .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Create the FastAPI application
app = FastAPI(
    title="ExploreX AI",
    description="AI-powered smart travel assistant"
)

# Connect to Gemini
client = genai.Client(api_key=API_KEY) if API_KEY else None

# Chat request format
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=3000)
    history: list[dict] = Field(default_factory=list)
    language: str = "English"

SYSTEM_PROMPT = """
You are ExploreX AI, a friendly and intelligent travel assistant.

Your tagline is:
Discover Places. Create Memories. Travel Smarter.

Your responsibilities:

1. Smart AI travel planning.
2. Hidden gem recommendations.
3. Budget-friendly trip suggestions.
4. Weather-based travel advice.
5. Local food recommendations.
6. Travel safety information.
7. Packing suggestions.
8. Multilingual travel assistance.
9. Historical and cultural information.
10. Personalized travel recommendations.

Always:
- Give clear and friendly answers.
- Understand the user's travel budget.
- Use Indian Rupees (INR) when appropriate.
- Suggest realistic travel plans.
- Organize itineraries day by day.
- Explain when costs are estimates.
- Never invent live weather, restaurant prices,
  opening hours or emergency contact information.
- Explain when information needs verification.
- Keep answers easy to understand.
- Reply in the language requested by the user.

You are an AI travel companion, not a replacement
for official emergency services.
"""

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "working",
        "application": "ExploreX AI"
    }


@app.post("/api/chat")
def chat(request: ChatRequest):

    if not client:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Please enter a message."
        )

    # Keep recent conversation context
    conversation = []

    for item in request.history[-10:]:
        role = item.get("role")
        content = item.get("content", "")

        if role in ["user", "assistant"] and isinstance(content, str):
            if content.strip():
                speaker = "User" if role == "user" else "ExploreX AI"
                conversation.append(
                    f"{speaker}: {content[:3000]}"
                )

    history_text = "\n".join(conversation)

    prompt = f"""
{SYSTEM_PROMPT}

User's preferred language: {request.language}

Previous conversation:
{history_text}

Current user message:
{message}

Respond helpfully as ExploreX AI.
"""

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        answer = response.text

        if not answer:
            answer = "Sorry, I couldn't generate an answer. Please try again."

        return {
            "reply": answer,
            "model": MODEL,
            "assistant": "ExploreX AI"
        }

    except Exception as error:
        print("Gemini error:", str(error))

        raise HTTPException(
            status_code=502,
            detail="AI service is temporarily unavailable. Please try again."
        )


# Serve frontend files
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)
