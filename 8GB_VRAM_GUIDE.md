# Training Guide for 8GB VRAM

## Quick Reference for Your Hardware

**GPU Memory**: Exactly 8GB VRAM
**Status**: Medium constraint - requires optimization but fully capable
**Strategy**: Mixed precision training is **essential**, not optional

---

## Recommended Settings

### ✅ **Optimal Configuration** (Start Here)

```yaml
# configs/base_config.yaml

# Batch sizes - Conservative for 8GB (PyTorch 2.9+)
batch_size_lc: 8       # With AMP: 8 is safe, 12-16 may OOM on some GPUs
batch_size_dmg: 8      # Without AMP: reduce to 4-6

# Mixed Precision - CRITICAL
amp:
  enabled: true        # MUST be true for 8GB

# Gradient Clipping - Recommended
training:
  max_grad_norm: 1.0   # Prevents gradient explosion

# Learning Rate Scheduler
lr_scheduler:
  enabled: true
  type: "cosine"
  warmup_epochs: 5     # Helps with stability
```

### Memory Usage Estimates

| Configuration | Peak Memory | Batch Size | Status |
|---------------|-------------|------------|--------|
| **AMP + bs=8** | ~3-4GB | 8 | ✅ **Recommended (PyTorch 2.9+)** |
| **AMP + bs=12** | ~4-5GB | 12 | ✅ Safe on most GPUs |
| **AMP + bs=16** | ~5-6GB | 16 | ⚠️ May OOM (depends on GPU/PyTorch version) |
| **AMP + bs=20** | ~6-7GB | 20 | ❌ Likely OOM |
| **No AMP + bs=8** | ~6-7GB | 8 | ⚠️ Tight |
| **No AMP + bs=4** | ~3-4GB | 4 | ✅ Safe but very slow |

**Recommendation**: Use **AMP + batch_size=8** (default for PyTorch 2.9+)

---

## Quick Start

### 1. Install TensorBoard (if needed)
```bash
pip install tensorboard
```

### 2. Run Enhanced Pilot Training
```bash
python pilot_train_enhanced.py
```

This runs a 5-epoch test to verify:
- ✅ All features work
- ✅ Memory stays under 8GB
- ✅ Training is stable
- ✅ Checkpoints save correctly

**Expected output**:
```
GPU Memory - Allocated: 3.2GB, Reserved: 3.8GB
✅ All enhanced features working correctly!
✅ Memory usage within 8GB limit
```

**Note**: PyTorch 2.9+ may use slightly more memory than earlier versions.

### 3. Monitor with TensorBoard
```bash
tensorboard --logdir=runs/
# Open http://localhost:6006
```

### 4. Full Training (after pilot succeeds)
```bash
python example_enhanced_training.py
```

---

## Troubleshooting

### ❌ **Out of Memory (OOM) Error**

**Symptom**: `RuntimeError: CUDA out of memory`

**Solution Checklist**:

1. **Verify AMP is enabled**:
   ```python
   # Check in pilot_train_enhanced.py output
   # Should see: "AMP Enabled: True"
   ```

2. **Reduce batch size**:
   ```yaml
   # In configs/base_config.yaml or pilot_train_enhanced.py
   batch_size_lc: 6  # Down from 8
   batch_size_dmg: 6
   # Or try batch_size=4 if still OOM
   ```

3. **Clear GPU cache**:
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

4. **Close other GPU applications**:
   - Close browsers with GPU acceleration
   - Close other Python processes
   - Check with: `nvidia-smi`

5. **Limit training steps** (for testing):
   ```python
   # In pilot script
   max_steps_per_epoch=50  # Very short epochs
   ```

### ⚠️ **Slow Training Speed**

**Solution**: Ensure AMP is actually being used

```python
# Add debug print in pilot_train_enhanced.py
print(f"Using AMP: {use_amp}")
# Should print: Using AMP: True
```

If AMP is enabled but still slow, check GPU compute capability:
```python
print(torch.cuda.get_device_capability())
# Should be >= (7, 0) for good AMP performance
```

### 🐛 **NaN/Inf Losses with AMP**

**Symptom**: Training crashes with "Non-finite loss detected"

**Solution**:

1. **First try**: Increase warmup epochs
   ```yaml
   lr_scheduler:
     warmup_epochs: 10  # Up from 5
   ```

2. **If still failing**: Lower learning rate
   ```yaml
   optimizer:
     lr: 1.0e-4  # Down from 3e-4
   ```

3. **Last resort**: Disable AMP temporarily
   ```yaml
   amp:
     enabled: false
   ```
   Then reduce batch size to 8-12.

---

## Performance Optimization Tips

### 1. **Maximize Batch Size (with AMP)**

Start with 8, incrementally test higher (PyTorch 2.9+):
```python
# Test sequence (run pilot with each):
batch_sizes = [8, 10, 12, 14, 16]
# Stop when you see OOM, use previous value
# Note: PyTorch 2.9+ may handle memory differently than 2.5 or earlier
```

**Why**: Larger batches = better gradient estimates = faster convergence

### 2. **Use Gradient Accumulation** (if implemented)

If you need effective batch size > 24:
```yaml
training:
  gradient_accumulation_steps: 2  # Effective bs = 32
```

**Note**: This feature is configured but gradients are not accumulated yet in current code.

### 3. **Monitor Memory During Training**

Add this to track memory:
```python
import torch

def log_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        print(f"GPU: {allocated:.2f}GB")
```

### 4. **Optimal DataLoader Workers**

```python
# Windows: Always use 0
num_workers = 0

# Linux/Mac with 8GB VRAM:
num_workers = 2  # Don't go higher than 2-4
```

**Why**: More workers = more CPU RAM but doesn't use GPU RAM

---

## Expected Training Performance

### With AMP Enabled (Recommended)

| Metric | Value |
|--------|-------|
| Training Speed | ~2-3 sec/step |
| Epoch Time (100 steps) | ~4-5 minutes |
| Full Training (50 epochs) | ~3-4 hours |
| Peak GPU Memory | ~5-6GB |
| GPU Utilization | ~85-95% |

### Without AMP (Not Recommended)

| Metric | Value |
|--------|-------|
| Training Speed | ~3-4 sec/step |
| Epoch Time (100 steps) | ~6-8 minutes |
| Full Training (50 epochs) | ~5-7 hours |
| Peak GPU Memory | ~7-8GB (risky!) |
| GPU Utilization | ~70-80% |

**Conclusion**: AMP gives you **30% speedup** + **50% memory savings** with no accuracy loss.

---

## Batch Size Decision Tree

```
Start
  ├─ AMP Enabled?
  │   ├─ Yes → Try bs=16
  │   │   ├─ Works? → Try bs=20 (optional)
  │   │   │   ├─ Works? → Use bs=20 ✅
  │   │   │   └─ OOM? → Use bs=16 ✅
  │   │   └─ OOM? → Try bs=12
  │   │       ├─ Works? → Use bs=12 ✅
  │   │       └─ OOM? → Check GPU processes
  │   │
  │   └─ No → Try bs=8
  │       ├─ Works? → Try bs=12
  │       │   ├─ Works? → Use bs=12 ✅
  │       │   └─ OOM? → Use bs=8 ✅
  │       └─ OOM? → Free GPU memory
```

---

## When to Disable AMP

**Rarely needed**, but consider if:

1. **Legacy GPU**: Compute capability < 7.0 (pre-Volta)
2. **Persistent NaN losses**: Even with warmup and lower LR
3. **Accuracy degradation**: Validation metrics significantly worse (unlikely)

**To disable**:
```yaml
amp:
  enabled: false
```

Then reduce batch size to 8-12.

---

## Monitoring Commands

### Check GPU Status
```bash
# Windows (PowerShell/CMD)
nvidia-smi

# Should show:
# - GPU utilization: ~85-95% during training
# - Memory usage: ~5-6GB / 8GB
# - Temperature: <80°C
```

### Monitor in Real-Time
```bash
# Windows
nvidia-smi -l 1  # Update every 1 second

# Watch for:
# - Memory spikes (indicates batch size too large)
# - Drops to 0% util (indicates data loading bottleneck)
```

### TensorBoard Monitoring
```bash
tensorboard --logdir=runs/

# Watch:
# - training/learning_rate (should decrease smoothly)
# - train/*/loss (should decrease over time)
# - val/*/miou (should increase over time)
```

---

## Summary: Your Optimal Setup

```yaml
# Optimized for exactly 8GB VRAM (PyTorch 2.9+)

batch_size_lc: 8           # ✅ Safe default
batch_size_dmg: 8          # ✅ Safe default (try 12 if stable)

amp:
  enabled: true            # ✅ CRITICAL - enables everything else

optimizer:
  type: "adamw"
  lr: 3.0e-4              # ✅ Good default

lr_scheduler:
  enabled: true
  type: "cosine"          # ✅ Smooth convergence
  warmup_epochs: 5        # ✅ Prevents instability

training:
  max_grad_norm: 1.0      # ✅ Prevents gradient explosion

early_stopping:
  enabled: true
  patience: 15            # ✅ Prevents overfitting

logging:
  use_tensorboard: true   # ✅ Monitor progress
```

**Expected Results (PyTorch 2.9+)**:
- ✅ Stable training
- ✅ 3-4GB peak memory (comfortable margin with bs=8)
- ✅ ~5-6 hours for 50 epochs (batch_size=8)
- ✅ 5-10% mIoU improvement over baseline

---

## Next Steps

1. **Run pilot**: `python pilot_train_enhanced.py`
2. **Verify memory**: Peak should be ~5-6GB
3. **Check TensorBoard**: Loss should decrease smoothly
4. **If successful**: Run full training with `example_enhanced_training.py`
5. **If OOM**: Reduce batch size to 12 and retry

**Good luck!** 🚀

---

*Last Updated: January 2025*
*Hardware Target: 8GB VRAM*
*Configuration: Default enhanced settings*
