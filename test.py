import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import requests

def create_embedding(text_list):
    r =requests.post("http://localhost:11434/api/embed",json={
        "model":"bge-m3",
        "input":text_list
    })

    embedding=r.json()['embeddings']
    return embedding

def inference(prompt):
    r =requests.post("http://localhost:11434/api/generate",json={
        "model":"llama3.1:8b",
        "prompt":prompt,
        "stream":False
    })
    response=r.json()
    return response

df=joblib.load("embeddings.joblib")

incomming_query=input("Ask your question: ")
question_embedding=create_embedding([incomming_query])[0]

#find similarity of question_embedding with other embeddings
similarity=cosine_similarity(np.vstack(df['embedding']),[question_embedding]).flatten()

top_results=5
max_indx=similarity.argsort()[::-1][0:top_results]
new_df=df.loc[max_indx]
# print("Top results:", new_df[['title','text','number']])

prompt=f'''Im teaching web development in my sigma web development course. Here are  video subtitle chunks containing video title, video number, start time in seconds, end time in seconds and the text at that time:
 
{new_df[['title','number','start','end','text']].to_json(orient='records')}
---------------------------------------------------------------------------------------------------------------------------------
{incomming_query}
User asked this question related to the  video chunks, you have to answer in human way (don't mention the above format, its just for you) where and how much  content is taught where ( in which video and what timestamps) and guide the user to go to that particular video. if user asks question unrelated question, tell him that you can only answer questions related to the course.'''
with open("prompt.txt","w") as f:
    f.write(prompt)
# for index, item in df.iterrows():
#     print(index, item['title'], item['number'], item['text'], item['start'], item['end'])

response=inference(prompt)["response"]
print(response)

with open("response.txt","w") as f:
    f.write(response)