from fastapi import FastAPI
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")
client = OpenAI(api_key=CAMPUSAI_API_KEY, base_url="https://campusai.compute.dtu.dk/api")

class TextInput(BaseModel):
    text: str

app = FastAPI(title="Task 3 - Text to persons")


def campusai_extract_persons(text):
    
    prompt = f"""Extract all person names from the text below.
    Return list of strings separated by // where each string is a name.
    Example: name1//name2//...
    If no names are found, return an empty list. Text: {text}"""
    history=[]
    history.append({"role": "user", "content": prompt})
    
    response = client.chat.completions.create(
    model="gemma3:latest",
    messages=history,
    stream=False # explicitly disable streaming
    )

    response = response.choices[0].message.content.split("//")
    clean_response = [x.strip() for x in response if x.strip()]

    #print(clean_response)
    return clean_response


@app.post("/v1/extract-persons")
def extract_persons(text: TextInput):
    persons=campusai_extract_persons(text)
    return {"persons": persons}


