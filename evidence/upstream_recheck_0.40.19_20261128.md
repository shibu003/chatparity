# Ollama 0.40.19 vs 0.32.9: four rendering findings (_debug_render_only, same inputs)

| model | case | think | digest 0.32.9 -> now | 0.32.9 | now | string identical |
|---|---|---|---|---|---|---|
| granite3.1-dense:2b | tools | None | fba1ad01113e -> fba1ad01113e | reproduced | reproduced | yes |
| phi4-mini | multiturn_tool | None | 78fad5d182a7 -> 78fad5d182a7 | reproduced | reproduced | yes |
| deepseek-r1:1.5b | tools | False | e0979632db5a -> e0979632db5a | reproduced | reproduced | yes |
| deepseek-r1:1.5b | tools | True | e0979632db5a -> e0979632db5a | reproduced | reproduced | yes |
| llama3.2:1b | multiturn_tool | None | baf6a787fdff -> baf6a787fdff | reproduced | reproduced | yes |

## granite: instruction and <|end_of_text|>, same input

`<|end_of_text|>` count is the same as HF's, so there is no extra one. The difference is its position: Ollama closes the system block right after "IBM.", where HF continues with the instruction.

| string | `<|tool_call|>` instruction | `<|end_of_text|>` count | system block |
|---|---|---|---|
| HF 3.1 template | True | 3 | `<\|start_of_role\|>system<\|end_of_role\|>Knowledge Cutoff Date: April 2024.\nToday's Date: November 28, 2026.\nYou are Granite, developed by IBM. You are a helpful AI assistant with access to the following tools. When a tool is required to answer the user's query, respond with <\|tool_call\|> followed by a JSON list of tools used. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.<\|end_of_text\|>` |
| Ollama 0.32.9 | False | 3 | `<\|start_of_role\|>system<\|end_of_role\|>Knowledge Cutoff Date: April 2024.\nYou are Granite, developed by IBM.<\|end_of_text\|>` |
| Ollama 0.40.19 | False | 3 | `<\|start_of_role\|>system<\|end_of_role\|>Knowledge Cutoff Date: April 2024.\nYou are Granite, developed by IBM.<\|end_of_text\|>` |

## granite3.1-dense:2b think=None

0.32.9:
```
<|start_of_role|>system<|end_of_role|>Knowledge Cutoff Date: April 2024.
You are Granite, developed by IBM.<|end_of_text|>

```
0.40.19:
```
<|start_of_role|>system<|end_of_role|>Knowledge Cutoff Date: April 2024.
You are Granite, developed by IBM.<|end_of_text|>

```

## phi4-mini think=None

0.32.9:
```
<|tool_call|>[{"name":"get_weather","arguments":{"city":"Tokyo"}]<|/tool_call|>
```
0.40.19:
```
<|tool_call|>[{"name":"get_weather","arguments":{"city":"Tokyo"}]<|/tool_call|>
```

## deepseek-r1:1.5b think=False

0.32.9:
```
<｜User｜>What is the weather in Tokyo right now?<｜Assistant｜>
```
0.40.19:
```
<｜User｜>What is the weather in Tokyo right now?<｜Assistant｜>
```

## deepseek-r1:1.5b think=True

0.32.9:
```
<｜User｜>What is the weather in Tokyo right now?<｜Assistant｜>
```
0.40.19:
```
<｜User｜>What is the weather in Tokyo right now?<｜Assistant｜>
```

## llama3.2:1b think=None

0.32.9:
```
<|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023

When you receive a tool call response, use the output to format an answer to the orginal user question.

You are a helpful assistant with tool calling capabilities.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the weather in Tokyo right now?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{"name": "get_weather", "parameters": {"city":"Tokyo"}}<|eot_id|><|start_header_id|>ipython<|end_header_id|>

{"temp_c": 18, "condition": "cloudy"}<|eot_id|><|start_header_id|>assistant<|end_header_id|>


```
0.40.19:
```
<|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023

When you receive a tool call response, use the output to format an answer to the orginal user question.

You are a helpful assistant with tool calling capabilities.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the weather in Tokyo right now?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{"name": "get_weather", "parameters": {"city":"Tokyo"}}<|eot_id|><|start_header_id|>ipython<|end_header_id|>

{"temp_c": 18, "condition": "cloudy"}<|eot_id|><|start_header_id|>assistant<|end_header_id|>


```
