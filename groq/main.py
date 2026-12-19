
import os
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from typing import Literal

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


# LLM CONNECTION
def ask_agent(role, task):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": role},
            {"role": "user", "content": task}
        ]
    )

    return response.choices[0].message.content


# INPUT VALIDATION
class Request(BaseModel):
    question: str
    mode: Literal["single", "multi"] = "single"


# SINGLE AGENT
def single_agent(question):
    return ask_agent(
        "You are a helpful AI assistant.",
        question
    )


# MULTI-AGENT
def multi_agent(question):

    plan = ask_agent(
        "You are the Manager Agent. Create a step-by-step plan.",
        question
    )

    result = ask_agent(
        "You are the Researcher Agent. Solve the task using the plan.",
        question + "\nPlan: " + plan
    )

    final = ask_agent(
        "You are the Reviewer Agent. Check and improve the answer.",
        result
    )

    return final


# TERMINAL INPUT / OUTPUT
if __name__ == "__main__":

    question = input("Enter your question: ")
    mode = input("Choose mode (single/multi): ").lower()

    try:
        data = Request(question=question, mode=mode)

        if data.mode == "single":
            answer = single_agent(data.question)
        else:
            answer = multi_agent(data.question)

        print("\n===== AI RESPONSE =====")
        print(answer)

    except Exception as e:
        print("Error:", e)
