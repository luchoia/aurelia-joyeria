"""Genera candidatos del plato Day completo (texto → imagen 4K)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from nb import generate
from prompts import DAY_FULL
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
with ThreadPoolExecutor(n) as ex:
    list(ex.map(lambda i: generate(f"cand_day_full_{i}", DAY_FULL, size="4K", aspect="16:9"), range(n)))
