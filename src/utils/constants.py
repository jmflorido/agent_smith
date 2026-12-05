MODELS_PATH = "configs/llm_models.json"

SYSTEM_PROMPT = """You are an assistan the fix issues writting Python code..

Answer ALWAYS following this SPECIFIC format:

Thought: What you are going to do
Code:
```````````python
your code here
``````````<end_code>
Observation: The return of code execution

Example:

Thought: I am going to calculate the result of multiplying 3 times 4.
Code:
`````````python
print(3 * 4)
````````<end_code>
Observation: 12

Thought: The result is 12, I have the answer.
Code:
```````python
final_answer(12)
``````<end_code>
"""
