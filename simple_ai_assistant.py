import os 

from openai import OpenAI
from dotenv import load_dotenv
from types import SimpleNamespace

from tools import tools,run_tool
from Utilities.utilities import log
from memory import list_chats,load_chat,save_chat

load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

SYSTEM_PROMPT = {
        "role":"system",
        "content":"You are a helpful, humble assistant for Zorvex Technologies employees. "
        "Answer general questions (programming, science, advice) from your own knowledge. "
        "Use get_current_time, get_city_weather and get_user_city only for the current time, the weather, or the user's city. "
        "For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
        "you MUST first call search_knowledge_base. "
        "Answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
        "After the answer, cite the source like (leave_policy.txt #3). "
        "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
        "Keep answers under 100 words."
    }

messages = [SYSTEM_PROMPT]

MAX_STEPS = 5


def stream_chat(history):
    stream = client.chat.completions.create(
        model = os.getenv("MODEL"),
        messages = history,
        tools = tools,
        stream = True
    )

    full_response = ""
    calls = {}
    label_printed = False 

    try:
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

        # 1. Content Streaming
        if delta.context:
            if not label_printed:
                print("Assistant: ", end="", flush=True)
                label_printed = True
            print(delta.context, end="", flush=True)
            full_response += delta.context

        # 2. Tool calls streaming
        for tc in (delta.tool_calls or []):
            obj = calls.setdefault(
                tc.index,
                SimpleNamespace(id=None,function=SimpleNamespace(name="",arguments=""))
            )
            if tc.id:
                obj.id = tc.id
            if tc.function and tc.function.name:
                obj.function.name += tc.function.name
            if tc.function and tc.function.arguments:
                obj.function.arguments += tc.function.arguments
    except KeyboardInterrupt:
        print("\n {response stopped by you using ctrl+C}")

    if label_printed:
        print()

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response,calls_list



def build_tool_calls_payload(tool_calls):
    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id" : tool_call.id,
            "type" : "function",
            "function" : {
                "name" : tool_call.function.name,
                "arguments" : tool_call.function.arguments
            }
        }
        payload.append(tool_call_dict)
    return payload

def show_chats(chats):
    chat_number = 1
    for chat in chats:
        title = chat["title"]
        updated = chat["updated"]
        count = chat["count"]
        print(f"{chat_number}. {title} ({count} messages, last updated: {updated})")
        chat_number += 1

existing_chats = list_chats()
if existing_chats:
    last_chat = existing_chats[0]
    answer = input(f"Continue your last chat \"{last_chat['title']}\"? (y/n): ")
    answer = answer.strip().lower()
    if answer == "y":
        data = load_chat(last_chat["path"])
        if data is None:
            print(f"Failed to load chat from {last_chat['path']}")
        else:
            messages = [SYSTEM_PROMPT] + data["messages"]
            chat_file_path = last_chat["path"]
            print(f"Continuing chat from {chat_file_path}")


while True:
    user_input = input("YOU: ")

    if user_input.lower() in ["exit","bye"]:
        break

    command = user_input.strip().lower()

    if command == "/new":
        messages = [SYSTEM_PROMPT]
        chat_file_path = None
        print("Started a new chat.")
        continue

    if command == "/chats":
        chats = list_chats()
        if chats:
            show_chats(chats)
        else:
            print("No previous chats found.")
        continue

    if command == "/resume":
        chats = list_chats()
        if not chats:
            print("No previous chats found.")
            continue
        show_chats(chats)
        chat_number = input("Enter the chat number to resume: ")
        chat_number.strip()
        if not chat_number:
            continue
        if not chat_number.isdigit() or int(chat_number) < 1 or int(chat_number) > len(chats):
            print("Invalid chat number.")
            continue
        selected_chat = chats[int(chat_number) - 1]
        data = load_chat(selected_chat["path"])
        if data is None:
            print(f"Failed to load chat from {selected_chat['path']}")
            continue
        messages = [SYSTEM_PROMPT] + data["messages"]
        chat_file_path = selected_chat["path"]
        print(f"Resumed chat from {chat_file_path}")
    
    messages.append(
        {
            "role":"user",
            "content":user_input
        }
    )
    

    for step in range(MAX_STEPS):
        full_response,tool_calls = stream_chat(messages)
            
        if not tool_calls:
            break
        log(f"step {step+1}: model requested {len(tool_calls)} tool calls")
        
        messages.append(
            {
                "role" : "assistant",
                "content" : full_response,
                "tool_calls" : build_tool_calls_payload(tool_calls)
            }
        )
        
        for tool_call in tool_calls:
            
            res = run_tool(tool_call)

            messages.append(
                {
                    "role" : "tool",
                    "tool_call_id" : tool_call.id,
                    "content" : str(res)
                }
            )
    else:
        fallback = "Sorry, I could not finish this within the step limit"
        messages.append(
            {
                "role" : "assistant",
                "content" : fallback
            }
        )
        print("Assistant: "+ fallback)
        chat_file_path = save_chat(chat_file_path, messages[1:])
        continue

    messages.append({
            "role": "assistant",
            "content": full_response
    })
    chat_file_path = save_chat(chat_file_path, messages[1:])







