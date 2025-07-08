from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("NousResearch/Hermes-2-Pro-Mistral-7B")
model = AutoModelForCausalLM.from_pretrained("NousResearch/Hermes-2-Pro-Mistral-7B")

# In-memory user data (for demo)
user_data = {}

def generate_response(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=200)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "chat": []})

@app.post("/chat", response_class=HTMLResponse)
async def chat(request: Request, user_id: str = Form(...), message: str = Form(...)):
    # Retrieve user history
    history = user_data.get(user_id, [])
    # Add new message
    history.append({"role": "user", "content": message})
    # Create prompt with history
    prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
    # Generate AI response
    ai_response = generate_response(prompt)
    history.append({"role": "ai", "content": ai_response})
    user_data[user_id] = history
    return templates.TemplateResponse("index.html", {"request": request, "chat": history, "user_id": user_id})
