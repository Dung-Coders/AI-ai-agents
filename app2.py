# Install required libraries: pip install openai streamlit

import streamlit as st
from openai import OpenAI

# Streamlit App
def main():
    # Header and subheader
    st.title("SUPER AI Agent")
    st.subheader("Ask your questions 💥")
    st.write("============================== AI Response ===========================")

    # Input box for user query
    user_input = st.chat_input("Enter your question:")

    if user_input:
        # OpenAI Client
        client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1"
        )

        # AI Response
        response = client.chat.completions.create(
            model="llama3:8b",  # You can replace with other models
            messages=[
                {"role": "system", "content": "You are a help assistant"},
                {"role": "user", "content": user_input}
            ],
            stream=True,
        )

        response_text = ""
        placeholder = st.empty()  
        for chunk in response:
            content = chunk.choices[0].delta.content
            for char in content:
                response_text += char
                placeholder.markdown(response_text) 

if __name__ == "__main__":
    main()