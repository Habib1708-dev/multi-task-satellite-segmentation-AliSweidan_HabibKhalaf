# DeepGlobe mIoU = 0.0000 & Checkpoint Saving Issues - Diagnosis & Fixes

## (A) Diagnosis Hypotheses (Ranked by Likelihood)

### 1. **All validation masks are `ignore_index=6` (Unknown/Void)** ⚠️ MOST LIKELY
   - **Why**: If all pixels in validation masks are class 6, `ConfusionMatrix.update()` filters them all out, leaving zero valid pixels
   - **Result**: Confusion matrix stays all zeros → mIoU = 0.0
   - **Evidence needed**: Check unique values in masks

### 2. **Predictions are all class 6 (ignore_index)** 
   - **Why**: Model might be predicting class 6 for all pixels (untrained model bias)
   - **Result**: All predictions get filtered out → no valid predictions → mIoU = 0.0
   - **Evidence needed**: Check unique values in predictions (argmax)

### 3. **Mask values are out of range [0-6]**
   - **Why**: Data loading/preprocessing bug might produce invalid class IDs (e.g., 255, 7, 8, etc.)
   - **Result**: After clamping to [0-6], many pixels might become class 6 → filtered out
   - **Evidence needed**: Check for values outside [0-6] in masks

### 4. **ConfusionMatrix filtering bug (pred vs target order)**
   - **Why**: In `ConfusionMatrix.update()`, filtering happens on `target_flat` but predictions might also contain ignore_index
   - **Current code**: Only filters target, but if predictions contain 6, they should also be filtered
   - **Result**: Predictions with class 6 contribute to confusion matrix incorrectly
   - **Evidence needed**: Check if predictions contain class 6

### 5. **Empty validation set after filtering**
   - **Why**: High percentage of ignore_index pixels (>90%) might leave very few valid pixels
   - **Result**: If all batches have >90% ignore_index, confusion matrix might be effectively empty
   - **Evidence needed**: Check % of ignore_index pixels per batch

---

## (B) Debug Instrumentation Code Snippets

Add these checks **inside the `validate()` function** in `src/engine/trainer.py`, right after line 204 (after `dg_metrics.update(logits, masks)`):

```python
# ===== DEEPGLOBE DEBUG CHECKS (add after line 204) =====
if step == 0:  # Only print for first batch to avoid spam
    # Check 1: Unique values in ground truth masks
    unique_gt = torch.unique(masks)
    print(f"\n[DEBUG DG] Batch 0 - Unique GT mask values: {unique_gt.tolist()}")
    
    # Check 2: Unique values in predictions (argmax)
    pred_dg = torch.argmax(logits, dim=1)
    unique_pred = torch.unique(pred_dg)
    print(f"[DEBUG DG] Batch 0 - Unique prediction values: {unique_pred.tolist()}")
    
    # Check 3: Percentage of ignore_index pixels
    total_pixels = masks.numel()
    ignore_pixels = (masks == 6).sum().item()
    ignore_percent = 100.0 * ignore_pixels / total_pixels
    print(f"[DEBUG DG] Batch 0 - Ignore pixels: {ignore_pixels}/{total_pixels} ({ignore_percent:.2f}%)")
    
    # Check 4: Invalid class IDs outside [0-6]
    invalid_mask = (masks < 0) | (masks > 6)
    invalid_count = invalid_mask.sum().item()
    if invalid_count > 0:
        invalid_values = torch.unique(masks[invalid_mask])
        print(f"[DEBUG DG] ⚠️ WARNING: {invalid_count} pixels with invalid class IDs: {invalid_values.tolist()}")
    else:
        print(f"[DEBUG DG] ✓ All mask values in valid range [0-6]")
    
    # Check 5: Valid pixels after filtering ignore_index
    valid_mask = masks != 6
    valid_pixels = valid_mask.sum().item()
    print(f"[DEBUG DG] Valid pixels (after filtering ignore_index=6): {valid_pixels}/{total_pixels} ({100.0*valid_pixels/total_pixels:.2f}%)")
    
    # Check 6: Prediction distribution
    pred_counts = torch.bincount(pred_dg.flatten(), minlength=7)
    print(f"[DEBUG DG] Prediction distribution: {pred_counts.tolist()}")
    
    # Check 7: Confusion matrix state (after first batch)
    if hasattr(dg_metrics, 'confusion_matrix'):
        cm = dg_metrics.confusion_matrix.get_confusion_matrix()
        print(f"[DEBUG DG] Confusion matrix sum (should be >0 if valid pixels exist): {cm.sum().item()}")
        print(f"[DEBUG DG] Confusion matrix diagonal (TPs): {torch.diag(cm).tolist()}")
```

**After the validation loop completes** (after line 218, before `dg_results = dg_metrics.compute()`), add:

```python
# ===== FINAL DEBUG CHECKS (add after line 218) =====
# Check final confusion matrix state
cm_final = dg_metrics.confusion_matrix.get_confusion_matrix()
print(f"\n[DEBUG DG FINAL] Total confusion matrix sum: {cm_final.sum().item()}")
print(f"[DEBUG DG FINAL] Confusion matrix:\n{cm_final}")
print(f"[DEBUG DG FINAL] Per-class IoU (before mean): {dg_metrics.confusion_matrix.compute_iou_per_class().tolist()}")
```

---

## (C) Checkpoint Fix Options

### Problem Analysis
- `CheckpointManager` uses strict `>` comparison: `if val_metrics['dg_mIoU'] > self.best_dg_miou:`
- Initial `best_dg_miou = 0.0`
- If `dg_mIoU = 0.0000`, then `0.0000 > 0.0` is **False**, so checkpoint is **not saved**
- Same issue for `xbd_iou_destroyed = 0.0000`

### Fix Option 1: Initialize best scores to -1.0 (RECOMMENDED) ✅
**Pros**: 
- Simple, minimal change
- Allows 0.0 to trigger first save
- Doesn't break "real training" behavior (still only saves on improvement)

**Cons**: 
- None significant

**Implementation**:
```python
# In CheckpointManager.__init__() (line 358-360):
self.best_dg_miou = -1.0  # Changed from 0.0
self.best_xbd_destroyed = -1.0  # Changed from 0.0
self.best_combined = -1.0  # Changed from 0.0
```

### Fix Option 2: Use `>=` instead of `>`
**Pros**: 
- Allows saving when metric equals current best

**Cons**: 
- Saves duplicate checkpoints when metric doesn't improve (wasteful)
- Not ideal for "real training" (saves every epoch even if no improvement)

**Implementation**:
```python
# In CheckpointManager.save_checkpoints() (lines 382, 390, 399):
if val_metrics['dg_mIoU'] >= self.best_dg_miou:  # Changed from >
if val_metrics['xbd_iou_destroyed'] >= self.best_xbd_destroyed:  # Changed from >
if combined_score >= self.best_combined:  # Changed from >
```

### Fix Option 3: Save first epoch checkpoint unconditionally
**Pros**: 
- Guarantees at least one checkpoint exists

**Cons**: 
- Requires tracking epoch number
- More complex logic
- Might save poor checkpoints unnecessarily

**Implementation**:
```python
# In CheckpointManager.save_checkpoints(), add at the start:
if epoch == 1:
    # Force save first epoch checkpoints (even if metric is 0.0)
    if self.best_dg_miou == -1.0:  # or 0.0 if using Option 1
        self.best_dg_miou = val_metrics['dg_mIoU']
        self._save_checkpoint(...)  # Save best_dg_miou.pth
    # Similar for other checkpoints...
```

### **RECOMMENDED FIX**: Option 1 (initialize to -1.0)
This is the cleanest solution that ensures pilot runs always produce checkpoints while maintaining proper "improvement-only" behavior for real training.

---

## (D) MetricAccumulator Verification Checklist

### 1. **Shape Handling**
- ✅ **Verify**: `logits` shape is `[N, C, H, W]` where C=7 for DeepGlobe
- ✅ **Verify**: `masks` shape is `[N, H, W]`
- ✅ **Verify**: `get_predicted_classes()` uses `dim=1` (correct for `[N, C, H, W]`)
- **Check**: Add assert in `MetricAccumulator.update()`:
  ```python
  assert logits.dim() == 4, f"Expected logits [N,C,H,W], got {logits.shape}"
  assert masks.dim() == 3, f"Expected masks [N,H,W], got {masks.shape}"
  assert logits.shape[0] == masks.shape[0], "Batch size mismatch"
  assert logits.shape[2:] == masks.shape[1:], "Spatial size mismatch"
  ```

### 2. **Argmax Dimension**
- ✅ **Current**: `torch.argmax(logits, dim=1)` → `[N, H, W]` ✓ CORRECT
- **Verify**: Output shape matches masks shape

### 3. **Ignore Masking**
- ⚠️ **Potential Issue**: `ConfusionMatrix.update()` filters `target_flat != ignore_index`, but **doesn't filter predictions**
- **Problem**: If predictions contain `ignore_index=6`, they contribute to confusion matrix incorrectly
- **Fix needed**: Filter predictions too:
  ```python
  # In ConfusionMatrix.update() (line 52-55):
  if self.ignore_index is not None:
      valid_mask = (target_flat != self.ignore_index) & (pred_flat != self.ignore_index)  # ADD pred check
      pred_flat = pred_flat[valid_mask]
      target_flat = target_flat[valid_mask]
  ```

### 4. **Confusion Matrix Accumulation**
- ✅ **Verify**: `torch.bincount()` indices calculation: `indices = num_classes * target_flat + pred_flat`
- ✅ **Verify**: Reshape to `[num_classes, num_classes]` is correct
- **Check**: Add debug print to see confusion matrix values:
  ```python
  print(f"Confusion matrix after batch:\n{self.confusion_matrix}")
  ```

### 5. **IoU Formula with ignore_index**
- ✅ **Current**: `compute_iou_per_class()` computes IoU correctly: `TP / (TP + FP + FN)`
- ✅ **Current**: `MetricAccumulator.compute()` excludes `ignore_index` from mean calculation
- **Verify**: Valid classes list excludes `ignore_index` correctly:
  ```python
  valid_classes = list(range(self.num_classes))
  if self.ignore_index is not None and self.ignore_index < self.num_classes:
      valid_classes.remove(self.ignore_index)  # ✓ CORRECT
  ```

### 6. **Minimal Corrected Pseudocode for mIoU with ignore_index**

```python
def compute_miou_with_ignore(pred: Tensor, target: Tensor, num_classes: int, ignore_index: int):
    """
    pred: [N, H, W] predicted class indices
    target: [N, H, W] ground truth class indices
    """
    # Flatten
    pred_flat = pred.flatten()  # [N*H*W]
    target_flat = target.flatten()  # [N*H*W]
    
    # CRITICAL: Filter BOTH pred and target where target == ignore_index
    # Also filter where pred == ignore_index (predictions shouldn't predict ignore)
    valid_mask = (target_flat != ignore_index) & (pred_flat != ignore_index)
    pred_flat = pred_flat[valid_mask]
    target_flat = target_flat[valid_mask]
    
    if len(pred_flat) == 0:
        return 0.0  # No valid pixels
    
    # Clamp to valid range
    pred_flat = torch.clamp(pred_flat, 0, num_classes - 1)
    target_flat = torch.clamp(target_flat, 0, num_classes - 1)
    
    # Build confusion matrix
    indices = num_classes * target_flat + pred_flat
    confusion_vector = torch.bincount(indices, minlength=num_classes * num_classes)
    cm = confusion_vector.reshape(num_classes, num_classes)
    
    # Compute IoU per class
    tp = torch.diag(cm).float()  # True positives
    fp = cm.sum(dim=0).float() - tp  # False positives
    fn = cm.sum(dim=1).float() - tp  # False negatives
    
    union = tp + fp + fn
    iou_per_class = torch.where(union > 0, tp / union, torch.zeros_like(tp))
    
    # Exclude ignore_index from mean
    valid_classes = [i for i in range(num_classes) if i != ignore_index]
    valid_iou = iou_per_class[valid_classes]
    
    mIoU = valid_iou.mean().item()
    return mIoU
```

---

## Summary of Required Fixes

1. **Add debug instrumentation** to `validate()` function (see Section B)
2. **Fix CheckpointManager initialization**: Change `0.0` → `-1.0` (see Section C, Option 1)
3. **Fix ConfusionMatrix filtering**: Filter predictions with `ignore_index` too (see Section D, item 3)
4. **Add shape assertions** in `MetricAccumulator.update()` (see Section D, item 1)

These fixes will:
- ✅ Identify why mIoU is 0.0000 (via debug prints)
- ✅ Ensure all 3 checkpoint files are created in pilot runs
- ✅ Fix potential bug where predictions with ignore_index contribute to confusion matrix incorrectly
