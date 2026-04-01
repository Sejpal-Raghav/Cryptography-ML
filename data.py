"""
PRNG Classification Dataset Generator
IEEE Research: ML-based Randomness Auditing
"""

import numpy as np
import pandas as pd
import os
import random
import secrets
import hashlib
from tqdm import tqdm
from Crypto.Cipher import ARC4, AES
from Crypto.Random import get_random_bytes

# ─────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────
MASTER_SEED  = 42
N_SAMPLES    = 10000          # per generator
SEQ_LENGTHS  = [256, 1024, 4096, 16384]
OUTPUT_DIR   = "dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(MASTER_SEED)
random.seed(MASTER_SEED)


# ─────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────
def bytes_to_bits(b, n):
    """Convert bytes to exactly n bits."""
    bits = np.unpackbits(np.frombuffer(b, dtype=np.uint8))
    return bits[:n]

def int_to_bits(val, width):
    return [(val >> i) & 1 for i in range(width)]


# ─────────────────────────────────────────
# WEAK PRNG GENERATORS (label = 1)
# ─────────────────────────────────────────

def gen_lcg(n, seed=None):
    """
    Linear Congruential Generator.
    Parameters from Numerical Recipes.
    """
    seed  = seed if seed is not None else secrets.randbits(32)
    a, c, m = 1664525, 1013904223, 2**32
    state = seed
    bits  = []
    while len(bits) < n:
        state = (a * state + c) % m
        bits.extend(int_to_bits(state, 32))
    return np.array(bits[:n], dtype=np.uint8)


def gen_lfsr(n, seed=None):
    """
    16-bit LFSR with primitive polynomial x^16+x^15+x^13+x^4+1.
    Short period = 2^16 - 1 = 65535. Intentionally weak.
    """
    seed  = seed if seed is not None else (secrets.randbits(16) or 1)
    taps  = {16, 15, 13, 4}
    state = seed & 0xFFFF or 1    # state must be nonzero
    bits  = []
    while len(bits) < n:
        feedback = 0
        for t in taps:
            feedback ^= (state >> (t - 1)) & 1
        state = ((state << 1) | feedback) & 0xFFFF
        bits.append(state & 1)
    return np.array(bits[:n], dtype=np.uint8)


def gen_mt19937(n, seed=None):
    """
    Mersenne Twister with fixed/weak seed.
    Cryptographically broken — state recoverable after 624 outputs.
    """
    seed = seed if seed is not None else MASTER_SEED
    rng  = random.Random(seed)
    bits = []
    while len(bits) < n:
        word = rng.getrandbits(32)
        bits.extend(int_to_bits(word, 32))
    return np.array(bits[:n], dtype=np.uint8)


def gen_rc4_weak(n, seed=None):
    """
    RC4 with a 3-byte weak key.
    Exhibits known keystream bias (FMS attack).
    """
    # Vary the weak key slightly using seed so sequences differ
    seed  = seed if seed is not None else 0
    key   = bytes([seed % 256, (seed >> 8) % 256, 0x00])
    nbytes = (n + 7) // 8 + 1          # always enough bytes
    cipher = ARC4.new(key)
    raw    = cipher.encrypt(bytes(nbytes))
    return bytes_to_bits(raw, n)


def gen_c_stdlib_rand(n, seed=None):
    """
    Simulate C stdlib rand() via LCG with ANSI C parameters.
    Only uses low bits — known to be non-random in low-order bits.
    """
    seed  = seed if seed is not None else 1   # C default seed
    state = seed
    bits  = []
    while len(bits) < n:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        # stdlib rand() typically uses bits 30-16 only
        val = (state >> 16) & 0x7FFF
        bits.extend(int_to_bits(val, 15))
    return np.array(bits[:n], dtype=np.uint8)


# ─────────────────────────────────────────
# SECURE SOURCES (label = 0)
# ─────────────────────────────────────────

def gen_urandom(n, seed=None):
    """OS entropy pool — /dev/urandom on Linux."""
    nbytes = (n + 7) // 8 + 1
    return bytes_to_bits(os.urandom(nbytes), n)


def gen_aes_ctr_drbg(n, seed=None):
    """
    AES-128-CTR used as a DRBG.
    Fresh random key + nonce per sequence.
    Approximates NIST SP800-90A AES-CTR-DRBG.
    """
    key    = get_random_bytes(16)
    nonce  = get_random_bytes(8)
    nbytes = (n + 7) // 8 + 1
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
    raw    = cipher.encrypt(bytes(nbytes))
    return bytes_to_bits(raw, n)


def gen_chacha20(n, seed=None):
    """ChaCha20-based CSPRNG via os.urandom seeded freshly."""
    # Python's secrets/os.urandom uses ChaCha20 on Linux kernel >= 5.17
    # We approximate via independent calls for portability
    nbytes = (n + 7) // 8 + 1
    return bytes_to_bits(secrets.token_bytes(nbytes), n)


# ─────────────────────────────────────────
# GENERATOR REGISTRY
# ─────────────────────────────────────────
GENERATORS = {
    # name          : (function,          label)
    "LCG"           : (gen_lcg,           1),
    "LFSR"          : (gen_lfsr,          1),
    "MT19937"       : (gen_mt19937,       1),
    "RC4_weak"      : (gen_rc4_weak,      1),
    "C_stdlib_rand" : (gen_c_stdlib_rand, 1),
    "urandom"       : (gen_urandom,       0),
    "AES_CTR_DRBG"  : (gen_aes_ctr_drbg,  0),
    "ChaCha20"      : (gen_chacha20,      0),
}


# ─────────────────────────────────────────
# GENERATION LOOP
# ─────────────────────────────────────────
for seq_len in SEQ_LENGTHS:
    print(f"\n{'='*50}")
    print(f"Generating sequences of length {seq_len} bits")
    print(f"{'='*50}")

    records = []

    for gen_name, (gen_fn, label) in GENERATORS.items():
        print(f"  [{gen_name}] generating {N_SAMPLES} sequences...")

        for i in tqdm(range(N_SAMPLES), ncols=70):
            # Use deterministic but varied seed per sample
            sample_seed = MASTER_SEED ^ (hash(gen_name) & 0xFFFFFFFF) ^ i

            seq = gen_fn(seq_len, seed=sample_seed)

            assert len(seq) == seq_len, \
                f"Length mismatch: got {len(seq)}, expected {seq_len}"
            assert set(seq).issubset({0, 1}), \
                f"Non-binary values in sequence from {gen_name}"

            # Store as compact hex string to save space
            packed = np.packbits(seq).tobytes()
            hex_seq = packed.hex()

            records.append({
                "hex_sequence" : hex_seq,
                "seq_length"   : seq_len,
                "generator"    : gen_name,
                "label"        : label,   # 1=weak, 0=secure
                "sample_id"    : i,
            })

    # ── Save to Parquet ──────────────────
    df = pd.DataFrame(records)

    out_path = os.path.join(OUTPUT_DIR, f"prng_dataset_len{seq_len}.parquet")
    df.to_parquet(out_path, index=False)

    print(f"\n  Saved: {out_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Label distribution:\n{df.groupby(['generator','label']).size()}\n")


# ─────────────────────────────────────────
# METADATA FILE (for reproducibility)
# ─────────────────────────────────────────
import json, datetime

meta = {
    "master_seed"    : MASTER_SEED,
    "n_samples"      : N_SAMPLES,
    "seq_lengths"    : SEQ_LENGTHS,
    "generators"     : {k: {"label": v[1]} for k, v in GENERATORS.items()},
    "total_sequences": N_SAMPLES * len(GENERATORS) * len(SEQ_LENGTHS),
    "generated_on"   : datetime.datetime.now().isoformat(),
}

with open(os.path.join(OUTPUT_DIR, "dataset_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("Dataset generation complete.")
print(f"Total sequences: {meta['total_sequences']:,}")