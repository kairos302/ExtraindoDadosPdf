import pdfplumber
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_deepseek import ChatDeepSeek
import os
from apiKey import getApi


os.environ["DEEPSEEK_API_KEY"] = getApi()

pdf_path = 'pdfs/boletoPagamento.pdf' 

text = ''
with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        text += page.extract_text()
        # break # pegar apenas página 1

llm = ChatDeepSeek(
    model="deepseek-v4-pro", 
    temperature=0)


template = """
    apenas o valor total somente

    Retorne os dados no formato JSON 
    {text}
"""

prompt = PromptTemplate(
    input_variables=['text'],
    template=template,
)

chain = prompt | llm | JsonOutputParser()

response = chain.invoke({'text': text})

print(response)


#pip3 install -U langchain-deepseek
#pip3 install pdfplumber python-dotenv langchain langchain_openai


#https://jsonformatter.curiousconcept.com/#
#.venv\Scripts\activate 