
import logging
import time
import uuid

# ==================================
# 1. CONFIGURATION
# ==================================

CONFIG = {
    "MODEL_ID": "your-model-id",
    "TEMPERATURE": 0.2,
    "MAX_TOKENS": 150,
    "MAX_HISTORY": 6,
    "MAX_STEPS": 5,
    "TIMEOUT": 10
}

# ==================================
# 2. MEMORY AND STATE
# ==================================

MEMORY = {}
STATE = {}
TELEMETRY = []

# ==================================
# 3. LOGGING
# ==================================

logging.basicConfig(level=logging.INFO)


# ==================================
# 4. KNOWLEDGE / DATABASE
# ==================================

DATABASE = {
    "ST101": {
        "attendance": 85,
        "fees": "Paid"
    }
}


# ==================================
# 5. DEFINE TOOLS / FUNCTIONS
# ==================================

def get_attendance(student_id):

    data = DATABASE.get(student_id)

    if data is None:
        return "Student not found"

    return f"Attendance: {data['attendance']}%"


def get_fee_status(student_id):

    data = DATABASE.get(student_id)

    if data is None:
        return "Student not found"

    return f"Fee Status: {data['fees']}"


# ==================================
# 6. REGISTER AVAILABLE TOOLS
# ==================================

TOOLS = {
    "attendance": get_attendance,
    "fees": get_fee_status
}


# ==================================
# 7. SELECT TOOL
# ==================================

def select_tool(question):

    q = question.lower()

    student_id = None

    for word in question.upper().split():

        if word.startswith("ST"):
            student_id = word.strip(".,?!")
            break

    if "attendance" in q:

        if not student_id:
            return None, {}, "Please provide student ID."

        return "attendance", {
            "student_id": student_id
        }, None

    if "fee" in q:

        if not student_id:
            return None, {}, "Please provide student ID."

        return "fees", {
            "student_id": student_id
        }, None

    return None, {}, "Information unavailable."


# ==================================
# 8. EXECUTE TOOL
# ==================================

def execute_tool(name, arguments):

    if name not in TOOLS:
        raise ValueError("Invalid tool")

    return TOOLS[name](**arguments)


# ==================================
# 9. GENERATE RESPONSE
# ==================================

def generate_response(question, result, history):

    return str(result)


# ==================================
# 10. MAIN AGENT WORKFLOW
# ==================================

def run_agent(question, session_id="S1"):

    trace_id = str(uuid.uuid4())

    start = time.perf_counter()

    history = MEMORY.setdefault(session_id, [])

    try:

        if not question.strip():
            return "Invalid input"

        # Select tool

        name, arguments, notice = select_tool(question)

        # Execute tool

        if notice:
            result = notice

        else:
            result = execute_tool(name, arguments)

        # Generate response

        answer = generate_response(
            question, result, history
        )

        # Update memory

        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ])

        MEMORY[session_id] = history[-CONFIG["MAX_HISTORY"]:]

        # Update state

        STATE[session_id] = {
            "status": "completed",
            "last_tool": name
        }

        # Record telemetry

        duration = time.perf_counter() - start

        TELEMETRY.append({
            "trace_id": trace_id,
            "status": "success",
            "latency": round(duration, 3)
        })

        logging.info("Agent execution successful")

        return answer

    except Exception as error:

        logging.exception("Agent execution failed")

        STATE[session_id] = {
            "status": "failed"
        }

        TELEMETRY.append({
            "trace_id": trace_id,
            "status": "failed"
        })

        return "Error: " + str(error)


# ==================================
# 11. MAIN PROGRAM / TERMINATION
# ==================================

while True:

    question = input("User: ")

    if question.lower() in ["exit", "quit"]:
        break

    answer = run_agent(question)

    print("Agent:", answer)
