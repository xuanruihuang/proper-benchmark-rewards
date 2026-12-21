#!/bin/bash
# Addendum ten (12-17): Qwen3-32B-FP8 weights (Apache 2.0), into /dev/shm/hxr_opd (deleted after the runs).
# Fetched from the official Qwen repository on ModelScope (hf-mirror gave 3 MB/s); every file is checked against the size
# and, for LFS files, the sha256 listed by Hugging Face for revision aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df.
# Approved by the coordinating session 12-17.
M=/dev/shm/hxr_opd/Qwen3-32B-FP8; mkdir -p $M; L=/data/hxr/openproblems_denoise/code/e7e_files.txt
bad=0
while read -r f size sha; do
  if [ "$sha" != "-" ] && [ -f $M/$f ] && [ "$(sha256sum $M/$f | cut -d' ' -f1)" = "$sha" ]; then echo "$(date +%H:%M:%S) $f already_ok"; continue; fi
  rm -f $M/$f $M/$f.aria2
  aria2c -q -x 8 -s 8 -k 20M --file-allocation=none --max-tries=8 -d $M -o "$f" "https://www.modelscope.cn/models/Qwen/Qwen3-32B-FP8/resolve/master/$f"
  s="size_ok"; [ "$(stat -c %s $M/$f)" = "$size" ] || { s="size_BAD"; bad=1; }
  if [ "$sha" != "-" ]; then [ "$(sha256sum $M/$f | cut -d' ' -f1)" = "$sha" ] && s="$s sha_ok" || { s="$s sha_BAD"; bad=1; }; fi
  echo "$(date +%H:%M:%S) $f $s"
done < $L
du -sh $M; echo "SETUP_DONE bad=$bad"
