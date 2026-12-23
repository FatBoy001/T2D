"""
需要評估結果，他讀取的資料格式會是 (正確答案, 參考答案) => 評分
評分有以下幾種方式：
- 是否可以生成圖片，會是 bool
- S_task: 使用者描述與生成的圖片是否符合
- S_vis: 生成圖片與答案圖片是否符合

使用這個服務測試，以下示範例:
curl --fail-with-body http://127.0.0.1:7000/render \
  -H 'Content-Type: application/json' \
  --data '{"mermaid":"flowchart LR\n A[開始] --> B[完成]"}' \
  --output diagram.png

而 S_task 與 S_vis 是使用 app/prompts/system_prompts.py 中的 prompt 讓 LLM 做評分
服務會在 config.yaml 裡設定，透過 app/caller/caller.py 呼叫對應的 model 評分

正確答案格式在 dataset/FlowBenchCleanData 中，會是 mermaid 圖與 mermaid code 的組合。
最後輸出 csv 與 json，csv 為每筆資料評分 json 為最後的統計需要包含：成功生成率、S_task 平均與中位數、S_vis 平均與中位數
"""