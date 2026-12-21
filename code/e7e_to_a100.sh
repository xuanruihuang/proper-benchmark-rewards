#!/bin/bash
# Addendum ten, A100 route (approved by the coordinating session 12-17): run on the 5090. Copies the weights, the
# evaluation environment, the search dataset, the prompt sources and the scripts into /dev/shm/hxr_opd on the A100, then
# checks every weight file against its sha256 and the small tree against a sha256 list made here. Resumable.
A=USER@A100_HOST; S="ssh -i $HOME/.ssh/KEY -o BatchMode=yes -o ServerAliveInterval=30 -p PORT"
SRC=/data/hxr/openproblems_denoise; W=/dev/shm/hxr_opd/Qwen3-32B-FP8; T=/dev/shm/hxr_opd
cd $SRC
$S $A "mkdir -p $T/Qwen3-32B-FP8 $T/root/tmp $T/root/out $T/root/logs" < /dev/null
tree="env data_v1/pancreas_v1 src/discover/examples/denoising code/opd.py code/17_llm_search.py code/17b_eval_candidate.py code/e7e_files.txt"
for k in 1 2 3; do rsync -aR -e "$S" $tree $A:$T/root/ && break; sleep 10; done
echo "$(date +%H:%M:%S) tree rc=$?"
find $tree -type f | sort | xargs -d '\n' sha256sum > logs/e7e_tree.sha256
rsync -a -e "$S" logs/e7e_tree.sha256 $A:$T/root/
$S $A "cd $T/root && sha256sum --quiet -c e7e_tree.sha256 && echo tree_sha_ok" < /dev/null
ls $W | xargs -P 4 -I{} bash -c 'for k in 1 2 3 4 5; do rsync -a --partial --inplace -e "'"$S"'" '$W'/{} '$A:$T'/Qwen3-32B-FP8/ && break; sleep 10; done; echo "$(date +%H:%M:%S) {} sent"'
$S $A "cd $T/Qwen3-32B-FP8 && awk '\$3!=\"-\"{print \$3\"  \"\$1}' $T/root/code/e7e_files.txt | sha256sum -c; while read -r f s h; do [ \$(stat -c %s \$f) = \$s ] || echo SIZE_BAD \$f; done < $T/root/code/e7e_files.txt; du -sh ." < /dev/null
echo TRANSFER_DONE
