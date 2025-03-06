import json
from pydantic import BaseModel
from scribe.utils.localai import localai_client

class ResponseType(BaseModel):
    response: str
    reasoning: str = Field(description="A detailed explanation of the reasoning behind the response. Only provide reasoning in french.")

def run():
    # Create a client instance with your API key and base
    client = localai_client()

    # Use the new API format with structured output
    response = client.chat.completions.create(
        model="falcon3-1b-instruct",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, world!"}
        ],
        response_format={"type": "json_object"}
    )
    
    # Parse the response
    response_content = response.choices[0].message.content
    parsed_response = json.loads(response_content)
    
    # Convert to our Pydantic model
    structured_response = ResponseType(**parsed_response)
    
    print("Raw response:", response_content)
    print("\nStructured response:")
    print(f"Response: {structured_response.response}")
    print(f"Reasoning: {structured_response.reasoning}")
    
    return structured_response


