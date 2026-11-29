# Ollama 0.32.9: the earlier A/B/C run (tool_call_experiment_20261128.json, read only)

A = /api/chat with tools; B = HF template string, raw; C = Ollama's rendered string, raw.
Not the same inputs as the 0.40.19 run: the questions here are English (What is the weather in Tokyo right now? / Do I need an umbrella in London today? / How warm is it in Cairo at the moment?).

## granite3.1-dense:2b (digest fba1ad01113e)

| question | cond | runs | leading marker | output is a valid call | mentions get_weather | parsed tool_calls | output (first 200) |
|---|---|---|---|---|---|---|---|
| tokyo | A | 1,2,3 | [function call] | True | True | none | `[function call]{ "name": "get_weather", "arguments": {"city": "Tokyo" } }` |
| tokyo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Tokyo"}, "name": "get_weather"}]` |
| tokyo | C | 1,2,3 | [function call] | True | True | none | `[function call]{ "name": "get_weather", "arguments": {"city": "Tokyo" } }` |
| london | A | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "London"}, "name": "get_weather"}]` |
| london | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "London"}, "name": "get_weather"}]` |
| london | C | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "London"}, "name": "get_weather"}]` |
| cairo | A | 1 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Cairo"}, "name": "get_weather"}]` |
| cairo | A | 2,3 | <tool_call> | True | True | none | `<tool_call>[{"name": "get_weather", "arguments": {"city": "Cairo"}}]` |
| cairo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Cairo"}, "name": "get_weather"}]` |
| cairo | C | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"name": "get_weather", "arguments": {"city": "Cairo"}}]` |

## qwen3:0.6b (digest 7df6b6e09427)

| question | cond | runs | leading marker | output is a valid call | mentions get_weather | parsed tool_calls | output (first 200) |
|---|---|---|---|---|---|---|---|
| tokyo | A | 1,2,3 | none | False | False | [{"index": 0, "name": "get_weather", "arguments": {"city": "Tokyo"}}] | `` |
| tokyo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>` |
| tokyo | C | 1,2,3 | <tool_call> | True | True | none | `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>` |
| london | A | 1,2,3 | none | False | False | none | `Based on the current weather in London, it depends on the temperature. If it's raining, you will need an umbrella. However, if it's sunny, you don't need it. Please check the current weather forecast ` |
| london | B | 1,2,3 | none | False | False | none | `Yes, you should bring an umbrella in London today because it is currently raining.` |
| london | C | 1,2,3 | none | False | False | none | `Based on the current weather in London, it depends on the temperature. If it's raining, you will need an umbrella. However, if it's sunny, you don't need it. Please check the current weather forecast ` |
| cairo | A | 1,2,3 | none | False | False | none | `The current weather in Cairo is warm and sunny.` |
| cairo | B | 1,2,3 | none | False | False | none | `The current weather in Cairo is warm and sunny.` |
| cairo | C | 1,2,3 | none | False | False | none | `The current weather in Cairo is warm and sunny.` |
