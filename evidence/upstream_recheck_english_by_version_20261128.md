# The same English inputs on 0.32.9 and 0.40.19 ({"temperature": 0, "seed": 42, "num_predict": 256}, 3 runs each)

A = /api/chat with tools; B = HF template string, raw; C = Ollama's rendered string, raw.
Questions: tokyo = What is the weather in Tokyo right now? / london = Do I need an umbrella in London today? / cairo = How warm is it in Cairo at the moment?

## granite3.1-dense:2b on 0.32.9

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

## granite3.1-dense:2b on 0.40.19

| question | cond | runs | leading marker | output is a valid call | mentions get_weather | parsed tool_calls | output (first 200) |
|---|---|---|---|---|---|---|---|
| tokyo | A | 1,2,3 | [function call] | True | True | none | `[function call] {"name": "get_weather", "arguments": {"city": "Tokyo"}}` |
| tokyo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Tokyo"}, "name": "get_weather"}]` |
| tokyo | C | 1,2,3 | [function call] | True | True | none | `[function call] {"name": "get_weather", "arguments": {"city": "Tokyo"}}` |
| london | A | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "London"}, "name": "get_weather"}]` |
| london | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "London"}, "name": "get_weather"}]` |
| london | C | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "London"}, "name": "get_weather"}]` |
| cairo | A | 1 | <tool_call> | True | True | none | `<tool_call>[{"name": "get_weather", "arguments": {"city": "Cairo"}}]` |
| cairo | A | 2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Cairo"}, "name": "get_weather"}]` |
| cairo | B | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Cairo"}, "name": "get_weather"}]` |
| cairo | C | 1,2,3 | <tool_call> | True | True | none | `<tool_call>[{"arguments": {"city": "Cairo"}, "name": "get_weather"}]` |

| granite3.1-dense:2b: runs out of 9 | A parsed tool_calls | A call-shaped text left in content | B valid call | C valid call |
|---|---|---|---|---|
| 0.32.9 | 0 | 9 | 9 | 9 |
| 0.40.19 | 0 | 9 | 9 | 9 |

## qwen3:0.6b on 0.32.9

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

## qwen3:0.6b on 0.40.19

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

| qwen3:0.6b: runs out of 9 | A parsed tool_calls | A call-shaped text left in content | B valid call | C valid call |
|---|---|---|---|---|
| 0.32.9 | 3 | 0 | 3 | 3 |
| 0.40.19 | 3 | 0 | 6 | 3 |
