"""
這個py要負責呼叫外部開啟的 model，他需要先設定：
- url
- ports (可能多個)
- 要呼叫的model
- 其他基礎的設定像是多少token

這個部分只負責傳需求給 model 與接收，不考慮整理資料
input包含圖片與文字
"""