from langchain_community.utilities import SQLDatabase
from langchain_experimental.sql import SQLDatabaseChain
from langchain_openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# 1. Path to your SQLite DB file
db_path = "Retailware.db"  

# 2. Create LangChain SQLDatabase object
db = SQLDatabase.from_uri(f"sqlite:///{db_path}")

# 3. Connect to OpenAI LLM with temperature 0 for deterministic output
llm = OpenAI(model="gpt-4o-mini", temperature=0)

# 4. Create the SQLDatabaseChain with verbose output
db_chain = SQLDatabaseChain.from_llm(llm, db, verbose=True)

# 5. Test with a sample natural language question
question = "Which products have 0.0 stock? Give me a full list not limit to 5"
response = db_chain.run(question)
print(response)
