# 念のためバックアップ
mv .git ../onpolicy_git_backup_$(date +%Y%m%d_%H%M%S)

# リポジトリを作り直し
git init
git config user.name "JM8NXN"
git config user.email "jm8nxn@gmail.com"

# 追跡にのせる（.gitignore が効くので重い成果物は除外される）
git add .
git commit -m "Initial commit (code only; artifacts ignored)"

# リモートを正しい空リポに設定
git branch -M main
git remote add origin git@github.com:JM8NXN/uavstreaming_20251005.git

# いざ push！
git push -u origin main
