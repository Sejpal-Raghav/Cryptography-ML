# from nistrng import run_all_battery, pack_sequence, SP800_22R1A_BATTERY
# import numpy as np

# bits = np.random.randint(0, 2, 1024).astype(np.int8)
# packed = pack_sequence(bits)
# results = run_all_battery(packed, SP800_22R1A_BATTERY)

# for i, r in enumerate(results):
#     print(i, r)
    
# for i, r in enumerate(results):
#     if r is not None:
#         print(i, r[0].passed, r[1])
#         break
from nistrng import run_all_battery, pack_sequence, SP800_22R1A_BATTERY
import numpy as np
import os

def nist_predict_single(bits, pass_ratio=0.90):
    packed    = pack_sequence(bits)
    results   = run_all_battery(packed, SP800_22R1A_BATTERY)
    eligible  = [r[0].passed for r in results if r is not None]
    passed    = sum(eligible)
    threshold = max(1, int(len(eligible) * pass_ratio))
    print(f"  Eligible tests : {len(eligible)}")
    print(f"  Passed         : {passed}")
    print(f"  Threshold      : {threshold}")
    print(f"  Prediction     : {'SECURE (0)' if passed >= threshold else 'WEAK (1)'}")

# Verify at 16384 bits
print("Test: urandom (secure) at 16384 bits")
secure_bytes = os.urandom(2048)   # 2048 bytes = 16384 bits
secure_bits  = np.unpackbits(np.frombuffer(secure_bytes, dtype=np.uint8))[:16384].astype(np.int8)
nist_predict_single(secure_bits, pass_ratio=0.60)

print("\nTest: LCG (weak) at 16384 bits")
state = 12345
bits  = []
for _ in range(16384):
    state = (1664525 * state + 1013904223) % (2**32)
    bits.append(state & 1)
lcg_bits = np.array(bits, dtype=np.int8)
nist_predict_single(lcg_bits, pass_ratio=0.60)