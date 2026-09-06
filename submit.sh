#!/usr/bin/env bash
# Build the PA-1 Moodle submission tarball and check its structure.
# Format: CS683_PA1_2026.md > "Submission Instructions".
#
#   ./submit.sh            # build reports, check, tar
#   ./submit.sh --no-build # skip `make`, use existing PDFs
#   ./submit.sh --dry-run  # list what would go in, don't tar
set -euo pipefail
cd "$(dirname "$0")"

# Roll numbers from report/common.tex, ascending (rollno1 < rollno2 < ...).
ROLLS=(24b0918 24b0945 24b1057 24b1071)
printf '%s\n' "${ROLLS[@]}" | sort -c || { echo "roll numbers not sorted ascending"; exit 1; }
TOP=pa1-dhurandhar-microarchitecture
TAR="$(IFS=_; echo "${ROLLS[*]}")_pa1.tar.gz"

BUILD=1 DRY=0
for a in "$@"; do
  case "$a" in
    --no-build) BUILD=0 ;;
    --dry-run)  DRY=1 ;;
    *) echo "unknown arg: $a"; exit 2 ;;
  esac
done

# Required files: repo path -> path inside the tarball's top folder.
declare -A FILES=(
  [task1/src/conv_reorder.cpp]=task1/src/conv_reorder.cpp
  [task1/src/conv_unroll.cpp]=task1/src/conv_unroll.cpp
  [task1/src/conv_tile.cpp]=task1/src/conv_tile.cpp
  [task1/src/conv_simd.cpp]=task1/src/conv_simd.cpp
  [task1/src/conv_optimized.cpp]=task1/src/conv_optimized.cpp
  [task1/task1_report.pdf]=task1/task1_report.pdf
  [task2/src/matmul_simd.cpp]=task2/src/matmul_simd.cpp
  [task2/src/matmul_prefetch.cpp]=task2/src/matmul_prefetch.cpp
  [task2/src/matmul_optimized.cpp]=task2/src/matmul_optimized.cpp
  [task2/task2_report.pdf]=task2/task2_report.pdf
  [README.md]=README.md
)
# plots/ : "supporting figures referenced by the reports". Canonical names the
# format lists; adjust here if the reports settle on different figure names.
PLOTS=(
  task1_speedup_vs_size.png task1_speedup_vs_kernel.png
  task2_speedup_vs_size.png task2_prefetch_degree.png task2_prefetch_level.png
)

[ "$BUILD" = 1 ] && { echo ">> make"; make; }

# --- Check A: prefetch_raw must not be a live objective ------------------------
# matmul_prefetch_raw is a local-only extra stage. Its hooks in the Makefile /
# header / main.cpp must be commented out before submission (the .cpp file itself
# may stay). Fail if any uncommented reference remains.
praw=0
for f in task2/include/matmul.h task2/Makefile task2/src/main.cpp; do
  live="$(grep -nE 'prefetch_raw' "$f" 2>/dev/null | grep -vE ':[[:space:]]*(//|#|\*|/\*)' || true)"
  [ -z "$live" ] || { echo "ERROR  uncommented prefetch_raw in $f:"; echo "$live" | sed 's/^/         /'; praw=1; }
done
[ "$praw" = 0 ] || { echo; echo "comment out the prefetch_raw hooks above before submitting"; exit 1; }

# --- Flag B: plots/ is populated by hand --------------------------------------
echo
echo ">> plots/ must be populated MANUALLY before submitting."
echo "   The report figures live in answers/plots/ under different names."
echo "   You must verify each figure is the intended one and copy it to plots/"
echo "   with the canonical name below. This script only checks they exist."
echo

miss=0
for src in "${!FILES[@]}"; do
  [ -s "$src" ] || { echo "MISSING  $src"; miss=1; }
done
for p in "${PLOTS[@]}"; do
  [ -s "plots/$p" ] || { echo "MISSING  plots/$p"; miss=1; }
done
[ "$miss" = 0 ] || { echo; echo "fix the missing files above, then rerun"; exit 1; }

# Stale-PDF warning: any report source newer than a bundled PDF.
newest_tex="$(find report -name '*.tex' -printf '%T@\n' | sort -nr | head -1)"
for pdf in task1/task1_report.pdf task2/task2_report.pdf; do
  [ "$(stat -c %Y "$pdf")" -ge "${newest_tex%.*}" ] || echo "warn: $pdf is older than a report .tex -- run 'make' (or drop --no-build)"
done

# Stage and tar.
stage="$(mktemp -d)"; trap 'rm -rf "$stage"' EXIT
for src in "${!FILES[@]}"; do
  dst="$stage/$TOP/${FILES[$src]}"; mkdir -p "$(dirname "$dst")"; cp "$src" "$dst"
done
mkdir -p "$stage/$TOP/plots"
for p in "${PLOTS[@]}"; do cp "plots/$p" "$stage/$TOP/plots/$p"; done

if [ "$DRY" = 1 ]; then
  echo; echo "would include:"; ( cd "$stage" && find "$TOP" -type f | sort )
  exit 0
fi

tar -czf "$TAR" -C "$stage" "$TOP"
echo; echo "wrote $TAR"; echo; tar -tzf "$TAR" | sort
