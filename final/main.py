
import os
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from typing import Literal

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


# SHORT-TERM CONVERSATION MEMORY
conversation_memory = []

# SHARED MEMORY FOR AGENT COMMUNICATION
agent_memory = []


# INPUT VALIDATION
class Request(BaseModel):
    question: str
    mode: Literal["single", "multi"] = "single"


# LLM CONNECTION
def ask_agent(role, task):

    messages = [
        {"role": "system", "content": role}
    ]

    # Give agent previous conversation
    messages += conversation_memory[-12:]

    # Give agent shared information from other agents
    if agent_memory:
        memory = "\n".join(agent_memory[-10:])

        messages.append({
            "role": "system",
            "content": "Shared Agent Memory:\n" + memory
        })

    messages.append({
        "role": "user",
        "content": task
    })

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages
    )

    return response.choices[0].message.content


# SINGLE AGENT
def single_agent(question):

    return ask_agent(
        "You are a helpful conversational AI assistant. "
        "Use previous conversation memory to understand follow-up questions.",
        question
    )


# MULTI-AGENT
def multi_agent(question):

    # MANAGER AGENT
    plan = ask_agent(
        "You are the Manager Agent. Understand the user's "
        "request and create a clear execution plan.",
        question
    )

    agent_memory.append("Manager Agent Plan: " + plan)

    # RESEARCHER AGENT
    result = ask_agent(
        "You are the Researcher Agent. Use the manager's plan "
        "and shared memory to solve the user's task.",
        question + "\nManager's Plan:\n" + plan
    )

    agent_memory.append("Researcher Agent Result: " + result)

    # REVIEWER AGENT
    final = ask_agent(
        "You are the Reviewer Agent. Review the manager's plan "
        "and researcher's work using shared memory. "
        "Produce the final accurate answer.",
        question
    )

    agent_memory.append("Reviewer Agent Final: " + final)

    return final


# CONTINUOUS CHAT
def main():

    print("\n===== GROQ MULTI-AGENT CHAT =====")
    print("Commands: exit | clear")
    
    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Chat ended. Memory cleared.")
            break

        if question.lower() == "clear":
            conversation_memory.clear()
            agent_memory.clear()
            print("Memory cleared!")
            continue

        if not question:
            continue

        mode = input("Mode (single/multi): ").strip().lower()

        try:
            data = Request(question=question, mode=mode)

            if data.mode == "single":
                answer = single_agent(data.question)
            else:
                answer = multi_agent(data.question)

            print("\nAI:", answer)

            # SAVE CONVERSATION
            conversation_memory.append({
                "role": "user",
                "content": data.question
            })

            conversation_memory.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            print("\nError:", e)


if __name__ == "__main__":
    main()
