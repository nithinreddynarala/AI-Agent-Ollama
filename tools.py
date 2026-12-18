import json

import requests
from Utilities.utilities import log

from datetime import datetime



def curr_date_time():
    return datetime.now()

def get_curr_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url,timeout=10)
    response.raise_for_status()
    return response.text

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
    }
]

function_name_to_function_map = {
    "get_time" : curr_date_time,
    "get_weather" : get_curr_weather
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