#!/bin/bash
# list repo trees for the SLDBench control (GitHub API via the server proxy); data only, nothing executed
P="-x http://127.0.0.1:27891 -sL --max-time 60"
for r in wq-will/SimpleTES Open-Galapagos/EvoDuet; do
  echo "== $r"
  curl $P "https://api.github.com/repos/$r/git/trees/main?recursive=1" -o /tmp/hxr_tree.json
  python3 - <<'PY'
import json
t=json.load(open('/tmp/hxr_tree.json'))
for e in t.get('tree',[]):
    p=e['path']
    if any(k in p.lower() for k in ('scaling_law','ai_foundations','sldbench','reproduction')):
        print(e['type'], e.get('size',''), p)
print('truncated', t.get('truncated'), 'msg', t.get('message'))
PY
done
echo "== hf"
curl $P "https://huggingface.co/api/datasets/pkuHaowei/sldbench/tree/main?recursive=true" | python3 -c "import json,sys; [print(e['type'],e.get('size'),e['path']) for e in json.load(sys.stdin)]"
