# usage: commit.sh "message"   (local commit on benchmark-contract; never pushes)
set -e
cd ~/rob6323project
[ "$(git rev-parse --abbrev-ref HEAD)" = "benchmark-contract" ] || { echo "not on benchmark-contract"; exit 1; }
git config user.name "Anudamodaran Kumarakurup"
git config user.email "anu802anu@gmail.com"
git add -A
git status --short
git commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git log --oneline | head -3
