import wandb
import time

PROJECT = "jm8nxn-university-of-electro-communications/UAV"
api = wandb.Api()

total_deleted = 0
while True:
    # ページネーションのために毎回新しく取得
    runs = list(api.runs(PROJECT, filters={"state": "crashed"}, per_page=200))
    if not runs:
        break  # もう残ってない
    
    for run in runs:
        run.delete()
        total_deleted += 1
        time.sleep(0.1)  # レート制限対策（ゆっくりめ）
    
    print(f"Deleted {total_deleted} so far...")

print(f"All crashed runs deleted. Total: {total_deleted}")