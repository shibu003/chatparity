# qwen3:0.6b on Ollama 0.40.19, think=False, {"temperature": 0, "seed": 42, "num_predict": 256}, 3 runs each

A = /api/chat with tools; B = HF template string, raw; C = Ollama's rendered string, raw.
Questions: tokyo = What is the weather in Tokyo right now? / london = Do I need an umbrella in London today? / cairo = How warm is it in Cairo at the moment?

| question | cond | runs | leading marker | output is a valid call | mentions get_weather | parsed tool_calls | output (first 200) |
|---|---|---|---|---|---|---|---|
| tokyo | A | 1,2,3 | none | False | False | [{"index": 0, "name": "get_weather", "arguments": {"city": "Tokyo"}}] | `` |
| tokyo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>` |
| tokyo | C | 1,2,3 | <tool_call> | True | True | none | `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>` |
| london | A | 1,2,3 | none | False | False | none | `Yes, you will need an umbrella in London today.` |
| london | B | 1 | none | False | False | none | `Yes, you will need an umbrella in London today. The weather in London is currently cloudy and partly overcast, so it's recommended to carry an umbrella.` |
| london | B | 2,3 | none | False | False | none | `Yes, you will need an umbrella in London today. The weather in London is currently cloudy and partly rainy.` |
| london | C | 1,2,3 | none | False | False | none | `Yes, you will need an umbrella in London today.` |
| cairo | A | 1,2,3 | none | False | False | none | `The current weather in Cairo is warm and sunny.` |
| cairo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Cairo"}}\n</tool_call>` |
| cairo | C | 1,2,3 | none | False | False | none | `The current weather in Cairo is warm and sunny.` |
