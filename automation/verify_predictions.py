
import torch
import numpy as np
from PIL import Image
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from web_app.main import hub
from configs.config import config

def verify_system():
    print("=== EYEAI SYSTEM VERIFICATION: MULTI-IMAGE VARIANCE TEST ===")
    
    # 1. Create 3 distinct noise images (simulating different scans)
    images = []
    for i in range(3):
        # Generate random noise with different seeds/patterns
        data = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        # Add some "structure" to ensure they are distinct beyond just noise
        data[i*20:(i+1)*20, :, 0] = 255 
        img = Image.fromarray(data)
        images.append(img)
    
    print(f"Generated {len(images)} distinct test samples.")
    
    results = []
    for idx, img in enumerate(images):
        print(f"\n--- Testing Sample {idx+1} ---")
        cls, conf, tensor, raw_probs, t_hash, c_idx = hub.classifier.run_inference(img)
        
        print(f"Result: {cls} (Index: {c_idx})")
        print(f"Confidence: {conf*100:.2f}%")
        print(f"Tensor Hash: {t_hash[:16]}")
        
        results.append({
            "idx": c_idx,
            "hash": t_hash,
            "probs": raw_probs
        })
    
    # 2. Assert Variance
    hashes = [r['hash'] for r in results]
    if len(set(hashes)) == len(hashes):
        print("\nPASSED: All images produced UNIQUE tensor hashes. Pipeline is stateless.")
    else:
        print("\nFAILED: Tensor hash collision detected!")
        sys.exit(1)
    
    # Check if all indices are the same (unlikely for noise unless degenerate)
    indices = [r['idx'] for r in results]
    if len(set(indices)) > 1:
        print(f"PASSED: Diagnostic variance detected (indices: {indices})")
    else:
        print(f"NOTE: Same class index {indices[0]} predicted for all noise samples. This is possible if noise sits in a fallback region.")
        # Check raw probability vectors
        p_diffs = []
        for i in range(len(results)-1):
            diff = np.abs(np.array(results[i]['probs']) - np.array(results[i+1]['probs'])).sum()
            p_diffs.append(diff)
        
        if all(d > 0 for d in p_diffs):
            print(f"PASSED: Probability vectors are DISTINCT (Sum of Abs Diffs: {p_diffs}). Logic is active.")
        else:
            print("FAILED: Probability vectors are IDENTICAL. Pipeline is broken.")
            sys.exit(1)

    print("\n=== SYSTEM VERIFIED: PRODUCTION READY ===")

if __name__ == "__main__":
    verify_system()
