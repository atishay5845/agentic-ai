import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


def get_hotel_facilities():
    return "Hotel provides Wi-Fi, swimming pool, gym and restaurant."


def get_room_price():
    return "Standard room: Rs. 2000 per night. Deluxe room: Rs. 3500 per night."


SYSTEM_PROMPT = """
You are a helpful hotel information agent.

You can answer general hotel questions.

If the user asks about hotel facilities,
use the get_hotel_facilities tool.

If the user asks about room prices,
use the get_room_price tool.

Be polite and provide accurate answers.
"""


tools = [
    {
        "type": "function",
        "function":{
            "name": "get_hotel_facilities",
            "description": "get information about hotel faciliteis"
        }
    },
    { 
        "type": "function",
        "function":{
            "name": "get_room_price",
            "description": "get information about room prices"

        }
    }
]

tool_functions = {
    "get_hotel_facilities": get_hotel_facilities,
    "get_room_price": get_room_price
}


def run_agent(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    message = response.choices[0].message

    if message.tool_calls:
        messages.append(message)
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            result = tool_functions[name]()

            messages.append({
                'role':'tool',
                'tool_call_id':tool_call.id,
                'content': result
            })

        response = client.chat.completions.create(model=MODEL, messages=messages)
        return response.choices[0].message.content
    return message.content



while True:
    question = input("\n You:")
    if question.lower() == 'exit':
        break
    answer = run_agent(question)
    print("\n Agent: ",answer)