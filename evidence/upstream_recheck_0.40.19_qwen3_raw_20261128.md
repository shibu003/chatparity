# qwen3:0.6b on Ollama 0.40.19, think=False, {"temperature": 0, "seed": 42, "num_predict": 256}, 3 runs each

A = /api/chat with tools; B = HF template string, raw; C = Ollama's rendered string, raw.

| question | cond | distinct outputs | prefix | valid call | parsed tool_calls | output (run 1) |
|---|---|---|---|---|---|---|
| tokyo | A | 2 | none | False | none | `東京の天気は、現在の時間帯で確認できます。東京は朝から寒いですが、夜間は少し暑くても良いです。具体的な天気情報は、以下のAPIを参照してください。` |
| tokyo | B | 2 | none | False | none | `東京の天気は、現在の時間帯で確認できます。  \n东京では朝の朝早く、朝の朝が寒いです。  \n夕暮れは、朝の朝が寒いです。  \n夕暮れは、朝の朝が寒いです。` |
| tokyo | C | 1 | none | False | none | `東京の天気は、現在の時間帯で確認できます。東京は東京都市圈であり、天気予報は通常、東京都市圈の地域で表示されます。具体的な地域を選んで、天気予報を確認できます。` |
| osaka | A | 2 | none | False | none | `大阪の現在の気温は、現在の時間帯で確認できます。気温は、現在の時間帯で確認できます。` |
| osaka | B | 2 | none | False | none | `大阪の現在の気温は、現在の時間帯で確認できます。気温は、大阪の気温データを確認するためには、以下のAPIを使用できます。  \nAPIの詳細は、以下のURLで確認できます。  \nhttps://api.weatherapi.com/v3/weatherdata.json?query=city%3D大阪\n\nAPIを呼び出すには、以下のJSONオブジェクトを記載します。  \n{\n  "key": "yo` |
| osaka | C | 1 | none | False | none | `大阪の現在の気温は、現在の時間帯で確認できます。気温は、現在の時間帯（朝から）で表示されます。` |
| sapporo | A | 2 | none | False | none | `札幌の天気情報を確認できます。札幌の現在の気温は15度と予測しています。札幌は東京より東に位置するため、朝から寒いですが、夜は比較的良いです。札幌の天気情報を確認できます。` |
| sapporo | B | 2 | none | False | none | `札幌の天気は晴れています。札幌に傘は必要ありません。` |
| sapporo | C | 1 | none | False | none | `札幌の天気情報を確認できます。札幌の気温は15度と、湿度は65%です。札幌は東京より東に位置するため、朝から夜間は比較的寒いですが、朝の気温は比較的上昇しています。札幌は東京より東に位置するため、朝から夜間は比較的寒いですが、朝の気温は比較的上昇しています。` |
