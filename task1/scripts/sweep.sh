for t in naive reorder unroll tile simd optimized; do
  printf '%-10s ' "$t"; ./scripts/mpki.sh "$t" 2048 2048 3
done
