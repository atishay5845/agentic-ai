import os
import json

from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

# --------------------------------
# 1. CONFIGURATION
# --------------------------------

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL = os.getenv("MODEL", "gemini-3.8-flash")

app = FastAPI(title="AI Agent System")


# --------------------------------
# 2. SAMPLE KNOWLEDGE DATABASE
# --------------------------------

DATABASE = {
    "medical fever": "Fever may occur due to infection. Stay hydrated and consult a doctor.",
    "medical cold": "Common cold symptoms include sneezing, cough and sore throat.",
    "medical emergency": "Seek immediate medical attention during an emergency.",

    "hotel rooms and prices": "Single room: Rs. 2000. Double room: Rs. 3500.",
    "hotel facilities": "Hotel provides Wi-Fi, restaurant, parking and room service."
}

ROOMS = {
    "single": True,
    "double": True,
    "suite": False
}


# --------------------------------
# 3. PYDANTIC INPUT MODELS
# --------------------------------

class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    scenario: Literal["medical", "hotel", "general"] = "general"
    mode: Literal["single", "multi"] = "single"


class SearchInput(BaseModel):
    topic: str = Field(min_length=2)


class RoomInput(BaseModel):
    room_type: str


class AgentResponse(BaseModel):
    answer: str
    mode: str
    steps: list[str]


# --------------------------------
# 4. TOOLS / FUNCTIONS
# --------------------------------

def search_info(topic: str):
    words = topic.lower().split()

    results = [
        value for key, value in DATABASE.items()
        if any(word in key for word in words if len(word) > 2)
    ]

    return "\n".join(results) if results else "No matching information found."


def check_room_availability(room_type: str):
    available = ROOMS.get(room_type.lower())

    if available is None:
        return "Room type not found."

    return "Room available." if available else "Room not available."


# --------------------------------
# 5. TOOL REGISTRY
# --------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_info",
            "description": "Search the knowledge database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"}
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_room_availability",
            "description": "Check hotel room availability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_type": {"type": "string"}
                },
                "required": ["room_type"]
            }
        }
    }
]


# --------------------------------
# 6. TOOL EXECUTION
# --------------------------------

def execute_tool(name, arguments):

    if name == "search_info":
        args = SearchInput.model_validate_json(arguments)
        return search_info(args.topic)

    elif name == "check_room_availability":
        args = RoomInput.model_validate_json(arguments)
        return check_room_availability(args.room_type)

    return "Unknown tool."


# --------------------------------
# 7. LLM CONNECTION
# --------------------------------

def ask_llm(role, question):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": role},
            {"role": "user", "content": question}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content or ""


# --------------------------------
# 8. SINGLE AI AGENT
# --------------------------------

def single_agent(question, scenario):

    rules = {
        "medical": "Give general medical information only. Never diagnose or prescribe. Recommend professional medical help.",
        "hotel": "You are a hotel assistant. Answer about rooms, prices and facilities. Never claim a booking is completed.",
        "general": "You are a helpful information assistant."
    }

    system = rules[scenario] + """
    Use the available tools whenever database information is needed.
    Do not invent database results.
    """

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question}
    ]

    steps = []

    # Agent loop
    for i in range(3):

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2
        )

        msg = response.choices[0].message

        messages.append(msg.model_dump(exclude_none=True))

        # Final answer
        if not msg.tool_calls:
            return msg.content or "No response generated.", steps

        # Execute requested tools
        for call in msg.tool_calls:

            try:
                result = execute_tool(
                    call.function.name,
                    call.function.arguments
                )
            except Exception as e:
                result = "Tool error: " + str(e)

            steps.append(call.function.name)

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result)
            })

    return "Maximum agent steps reached.", steps


# --------------------------------
# 9. MULTI-AGENT SYSTEM
# MANAGER -> RESEARCHER -> REVIEWER
# --------------------------------

def multi_agent(question, scenario):

    # Agent 1: Manager
    plan = ask_llm(
        "You are the Manager Agent. Divide the user's task into clear steps.",
        question
    )

    # Knowledge retrieval for the researcher
    data = search_info(question)

    # Agent 2: Researcher / Worker
    draft = ask_llm(
        "You are the Specialist Agent. Solve the task using the provided data. "
        + scenario + " scenario.",
        "Question: " + question +
        "\nPlan: " + plan +
        "\nDatabase information: " + data
    )

    # Agent 3: Reviewer
    final = ask_llm(
        "You are the Reviewer Agent. Check the answer for accuracy, "
        "safety and completeness. Correct mistakes.",
        "Question: " + question +
        "\nDraft: " + draft
    )

    return final, ["Manager", "Researcher", "Reviewer"]


# --------------------------------
# 10. FASTAPI ENDPOINT
# --------------------------------

@app.post("/agent", response_model=AgentResponse)
def run_agent(request: AgentRequest):

    try:
        if request.mode == "single":
            answer, steps = single_agent(
                request.question, request.scenario
            )

        else:
            answer, steps = multi_agent(
                request.question, request.scenario
            )

        return AgentResponse(
            answer=answer,
            mode=request.mode,
            steps=steps
        )

    except Exception as e:
        print("Agent error:", e)
        raise HTTPException(
            status_code=500,
            detail="Agent execution failed. Check the server logs."
        )