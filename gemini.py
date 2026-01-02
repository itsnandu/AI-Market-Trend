# import os
# from dotenv import load_dotenv
# from google import genai


# # The client gets the API key from the environment variable `GEMINI_API_KEY`.
# client = genai.Client(api_key="GEMINI_API_KEY")

# response = client.models.generate_content(
#     model="gemini-2.5-flash", contents="Explain how AI works in a few words"
# )
# print(response.text)


# load_dotenv()

# Now GEMINI_API_KEY is available in os.environ
# client = genai.Client(api_key=os.getenv("AIzaSyBGH6d85o4pIw01Fbwad7vv5VelO_UNjE4"))

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # Load .env

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain how AI works in a few words"
)

print(response.text)

