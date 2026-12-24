import json

import requests
from Utilities.utilities import log
from rag import search

from datetime import datetime



def curr_date_time():
    return datetime.now()

def get_curr_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url,timeout=10)
    response.raise_for_status()
    return response.text

def knowledge_base_search(query):
    results = search(query, top_k = 2)
    log(f"Knowledge base search: {query}")
    for r in results:
        log(f"{r['score']:.2f} - {r['source']}#{r['chunk_id']} ")
    blocks = []
    for r in results:
        source_file_name = r["source"]
        chunk_id = r["chunk_id"]
        chunk_text = r["text"]
        header = f"[{source_file_name} #{chunk_id}]"
        block = f"[{header}\n{chunk_text}]"
        blocks.append(block)
    return "\n\n".join(blocks)

tools = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_time",
            "description" : "returns the current time",
            "parameters" : {
                "type" : "object",
                "properties" : {}
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_weather",
            "description" : "returns the current weather of given city",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string"
                    }
                },
                "required" : ["city"]
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "knowledge_base_search",
            "description" : "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident "
                            "reports and travel expense policies. Use it for any question about company policies or documents. "
                            "Returns the most relevant passages with their source.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The user's question, rewritten as a short, self-contained search query.",
                    }
                },
                "required" : ["query"]
            }
        }
    }
]

function_name_to_function_map = {
    "get_time" : curr_date_time,
    "get_weather" : get_curr_weather,
    "knowledge_base_search" : knowledge_base_search
}

def run_tool(tool_call):
    function_name = tool_call.function.name
    fn_args = {}
    try:
        fn_args = json.loads(tool_call.function.arguments or "{}")
        log(f"{function_name({fn_args})}")
        fn = function_name_to_function_map[function_name]
        res = fn(**fn_args)
        log(f"  {res}")
    except Exception as e:
        res = f"Error while running {function_name} : {e}"
    return str(res)