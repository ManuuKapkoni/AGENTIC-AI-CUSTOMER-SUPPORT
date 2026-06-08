from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from graph import graph

load_dotenv()

app = FastAPI(title="AGENTIC AI SUPPORT BOT")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class MessageRequest(BaseModel):
    message: str

@app.get("/")
def root():
    return {"message": "Welcome to Agentic support bot"}

@app.post("/chat")
def chat(request: MessageRequest):
    result = graph.invoke({"messages": [HumanMessage(content=request.message)]})
    messages = result["messages"]
    classification = messages[1].content if len(messages) > 1 else "unknown"
    final_response = messages[-1].content
    return {
        "classification": classification,
        "response": final_response
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)