# Enhancement Integration Plan

## Overview

This document outlines the plan to integrate and activate 6 implemented but unused enhancements in the multi-task satellite segmentation project.

| Enhancement | Current Status | Integration Effort |
|-------------|---------------|-------------------|
| Unified Focal Loss | Implemented, dead code | Low - Config change |
| TopK Dice Loss | Implemented, dead code | Low - Config change |
| Lovasz Loss | Implemented, dead code | Low - Config change |
| Uncertainty-Weighted MTL | Implemented, broken | Medium - Code fix |
| TTA (Test-Time Augmentation) | Implemented, not integrated | Medium - Validation integration |
| OHEM (Online Hard Example Mining) | Implemented, not integrated | High - Dataloader integration |

---

## 1. Advanced Losses (Unified Focal, TopK Dice, Lovasz)

### Current State
- **Implementation**: Complete in `src/losses/losses.py` (lines 397-800)
- **Problem**: Only triggered when `loss_type = "advanced"`, but configs default to `"ce_dice"` or `"ce_dice_focal"`
- **Factory Function**: `create_loss_function()` already supports `"advanced"` loss type

### Integration Steps

#### Step 1.1: Add Config Flag for Easy Activation
**File**: `configs/base_config.py`

```python
# Add new flag for quick advanced loss activation
"use_advanced_losses": False,  # Set True to use UnifiedFocal + TopKDice + Lovasz
```

#### Step 1.2: Update Loss Type Selection in Training Script
**File**: `pilot_train_enhanced.py`

Add logic to override loss type when advanced losses are requested:
```python
# After config loading (around line 118)
if config.get("use_advanced_losses", False) or args.loss == "advanced":
    config["loss_type_lc"] = "advanced"
    config["loss_type_dmg"] = "advanced"
```

#### Step 1.3: Add Command-Line Support (Already Exists)
The `--loss advanced` flag is already implemented in `pilot_train_enhanced.py` (line 79-83).

### Verification
```bash
python pilot_train_enhanced.py --loss advanced --epochs 3
```

### Expected Behavior
When `loss_type = "advanced"`:
- `AdvancedLoss` is created with:
  - `UnifiedFocalLoss` (weight: 0.5)
  - `TopKDiceLoss` (weight: 0.5, k=0.3)
  - `LovaszSoftmaxLoss` (weight: 0.3)

---

## 2. Uncertainty-Weighted Multi-Task Learning (MTL)

### Current State
- **Implementation**: Complete in `src/losses/losses.py` (lines 623-690)
- **Problem**: Module is created and passed to trainer, but **losses are never actually weighted**
- **Root Cause**: In `trainer.py:train_one_epoch()`, losses are computed separately without applying uncertainty weighting

### Integration Steps

#### Step 2.1: Fix Loss Weighting in Training Loop
**File**: `src/engine/trainer.py`

The current training loop computes losses independently:
```python
# Current broken code (lines 216-220, 264-268):
loss = dg_loss_fn(logits, masks)  # DG loss computed alone
loss = xbd_loss_fn(logits, masks)  # xBD loss computed alone
```

**Required Fix**: Modify `train_one_epoch()` to apply uncertainty weighting when `uncertainty_mtl` is provided.

**Option A: Joint Loss Computation (Recommended)**
Accumulate both task losses, then weight them together before backward pass.

```python
def train_one_epoch(
    model, dg_train, xbd_train, optimizer,
    dg_loss_fn, xbd_loss_fn, device, max_steps=None,
    max_grad_norm=None, scaler=None, uncertainty_mtl=None
):
    # ... existing setup ...

    # For uncertainty MTL, we need to compute both losses together
    # Modify the training loop to handle joint optimization

    for step in pbar:
        # Get batches from both datasets
        try:
            dg_images, dg_masks = next(dg_iter)
        except StopIteration:
            dg_iter = iter(dg_train)
            dg_images, dg_masks = next(dg_iter)

        try:
            xbd_images, xbd_masks = next(xbd_iter)
        except StopIteration:
            xbd_iter = iter(xbd_train)
            xbd_images, xbd_masks = next(xbd_iter)

        # Move to device
        dg_images, dg_masks = dg_images.to(device), dg_masks.to(device)
        xbd_images, xbd_masks = xbd_images.to(device), xbd_masks.to(device)

        optimizer.zero_grad()

        # Forward pass for both tasks
        with torch.amp.autocast('cuda', enabled=scaler is not None):
            dg_logits = model.forward('deepglobe', dg_images)
            xbd_logits = model.forward('xbd', xbd_images)

            dg_loss = dg_loss_fn(dg_logits, dg_masks)
            xbd_loss = xbd_loss_fn(xbd_logits, xbd_masks)

            # Apply uncertainty weighting
            if uncertainty_mtl is not None:
                combined_loss, weights_info = uncertainty_mtl([dg_loss, xbd_loss])
            else:
                combined_loss = dg_loss + xbd_loss

        # Backward pass
        if scaler is not None:
            scaler.scale(combined_loss).backward()
            # ... gradient clipping ...
            scaler.step(optimizer)
            scaler.update()
        else:
            combined_loss.backward()
            # ... gradient clipping ...
            optimizer.step()
```

**Option B: Alternating with Accumulated Weighting (Simpler)**
Keep alternating batches but apply uncertainty weight scaling to individual losses.

```python
# In the even step (DeepGlobe):
if uncertainty_mtl is not None:
    precision = torch.exp(-uncertainty_mtl.log_vars[0])
    loss = precision * dg_loss + 0.5 * uncertainty_mtl.log_vars[0]
else:
    loss = dg_loss

# In the odd step (xBD):
if uncertainty_mtl is not None:
    precision = torch.exp(-uncertainty_mtl.log_vars[1])
    loss = precision * xbd_loss + 0.5 * uncertainty_mtl.log_vars[1]
else:
    loss = xbd_loss
```

#### Step 2.2: Enable in Config
**File**: `configs/base_config.py`

```python
"uncertainty_mtl": {
    "enabled": True,  # Change from False to True
    "num_tasks": 2,
    "init_log_var": 0.0,
},
```

### Verification
```bash
python pilot_train_enhanced.py --uncertainty-mtl --epochs 5
```

### Expected Behavior
- Task weights should be printed each epoch: `MTL weights - DG: X.XXXX, xBD: X.XXXX`
- Weights should adapt based on task difficulty (higher uncertainty = lower weight)
- Model should automatically balance difficult vs easy tasks

---

## 3. Test-Time Augmentation (TTA)

### Current State
- **Implementation**: Complete in `src/utils/tta.py` (lines 1-280)
- **Problem**: Module exists but is never imported or called in validation/inference
- **TTAPredictor Class**: Supports identity, hflip, vflip, rot90, rot180, rot270

### Integration Steps

#### Step 3.1: Add TTA Config
**File**: `configs/base_config.py`

```python
# Add TTA configuration section
"tta": {
    "enabled": False,                    # Enable TTA during validation/inference
    "augmentations": ["identity", "hflip", "vflip"],  # Augmentations to use
    "merge_mode": "mean",                # "mean" or "max"
},
```

#### Step 3.2: Integrate TTA into Validation Loop
**File**: `src/engine/trainer.py`

```python
# Add import at top
from ..utils.tta import TTAPredictor

# Modify validate() function signature
def validate(
    model, dg_val, xbd_val, device,
    run_xbd=True, max_val_steps=None,
    use_tta=False, tta_augmentations=None, tta_merge_mode='mean'
):
    model.eval()

    # Create TTA predictor if enabled
    tta_predictor = None
    if use_tta:
        tta_predictor = TTAPredictor(
            model,
            augmentations=tta_augmentations or ['identity', 'hflip', 'vflip'],
            merge_mode=tta_merge_mode
        )
        print(f"[TTA] Enabled with {tta_predictor.augmentations}")

    # In the validation loop, replace model.forward() with TTA predict
    with torch.no_grad():
        for batch in dg_val:
            images, masks = batch
            images, masks = images.to(device), masks.to(device)

            if tta_predictor is not None:
                # TTA returns probabilities, need to get logits for metrics
                probs = tta_predictor.predict('deepglobe', images, return_probs=True)
                # Convert probs to pseudo-logits (log of probs)
                logits = torch.log(probs.clamp(min=1e-7))
            else:
                logits = model.forward('deepglobe', images)

            dg_metrics.update(logits, masks)
```

#### Step 3.3: Pass TTA Config Through Training Loop
**File**: `src/engine/trainer.py`

Update `train_multi_task()` to accept and pass TTA parameters:
```python
def train_multi_task(
    # ... existing params ...
    use_tta: bool = False,
    tta_config: Optional[Dict] = None,
):
    # ... in validation calls ...
    val_metrics = validate(
        model, dg_val, xbd_val, device,
        run_xbd=True, max_val_steps=max_val_steps,
        use_tta=use_tta,
        tta_augmentations=tta_config.get('augmentations') if tta_config else None,
        tta_merge_mode=tta_config.get('merge_mode', 'mean') if tta_config else 'mean'
    )
```

#### Step 3.4: Add Command-Line Flag
**File**: `pilot_train_enhanced.py`

```python
parser.add_argument(
    "--tta",
    action="store_true",
    help="Enable Test-Time Augmentation during validation"
)

# In main(), pass to trainer:
use_tta = args.tta or config.get("tta", {}).get("enabled", False)
tta_config = config.get("tta", {})
```

### Verification
```bash
python pilot_train_enhanced.py --tta --epochs 3
```

### Expected Behavior
- Validation should show `[TTA] Enabled with ['identity', 'hflip', 'vflip']`
- mIoU should improve by ~1-3% compared to non-TTA validation
- Validation will be ~3-6x slower (one forward pass per augmentation)

---

## 4. Online Hard Example Mining (OHEM)

### Current State
- **Implementation**: Complete in `src/data/sampling/ohem_sampler.py` (lines 1-313)
- **Problem**: `OHEMBatchSampler` exists but is never instantiated or connected to DataLoaders
- **Features**: Loss history tracking, temperature-controlled sampling, warmup phase

### Integration Steps

#### Step 4.1: Create OHEM-Aware DataLoader Factory
**File**: `src/data/dataloaders.py`

```python
from .sampling.ohem_sampler import OHEMBatchSampler

def create_dataloaders_with_ohem(
    batch_size, num_workers,
    deepglobe_metadata_path, xbd_metadata_path,
    ohem_config=None, seed=42
):
    """Create dataloaders with optional OHEM sampling."""

    # Create datasets (existing code)
    dg_train_dataset = DeepGlobeDataset(...)
    xbd_train_dataset = XBDDataset(...)

    # Check if OHEM is enabled
    use_ohem = ohem_config and ohem_config.get("enabled", False)

    if use_ohem:
        # Calculate steps per epoch
        dg_steps = len(dg_train_dataset) // batch_size
        xbd_steps = len(xbd_train_dataset) // batch_size

        # Create OHEM samplers
        dg_ohem_sampler = OHEMBatchSampler(
            dataset_size=len(dg_train_dataset),
            batch_size=batch_size,
            steps_per_epoch=dg_steps,
            temperature=ohem_config.get("temperature", 1.0),
            warmup_batches=ohem_config.get("warmup_batches", 100),
            eps=ohem_config.get("eps", 0.1),
            seed=seed
        )

        xbd_ohem_sampler = OHEMBatchSampler(
            dataset_size=len(xbd_train_dataset),
            batch_size=batch_size,
            steps_per_epoch=xbd_steps,
            temperature=ohem_config.get("temperature", 1.0),
            warmup_batches=ohem_config.get("warmup_batches", 100),
            eps=ohem_config.get("eps", 0.1),
            seed=seed
        )

        # Create dataloaders with OHEM batch samplers
        dg_train = DataLoader(
            dg_train_dataset,
            batch_sampler=dg_ohem_sampler,
            num_workers=num_workers
        )
        xbd_train = DataLoader(
            xbd_train_dataset,
            batch_sampler=xbd_ohem_sampler,
            num_workers=num_workers
        )

        # Store samplers for loss feedback
        dg_train.ohem_sampler = dg_ohem_sampler
        xbd_train.ohem_sampler = xbd_ohem_sampler
    else:
        # Standard dataloaders (existing code)
        dg_train = DataLoader(dg_train_dataset, batch_size=batch_size, shuffle=True, ...)
        xbd_train = DataLoader(xbd_train_dataset, batch_size=batch_size, shuffle=True, ...)

    return dg_train, dg_val, xbd_train, xbd_val
```

#### Step 4.2: Feed Losses Back to OHEM Sampler
**File**: `src/engine/trainer.py`

```python
def train_one_epoch(
    model, dg_train, xbd_train, optimizer,
    dg_loss_fn, xbd_loss_fn, device, max_steps=None,
    max_grad_norm=None, scaler=None, uncertainty_mtl=None
):
    # ... existing code ...

    # Check if OHEM is enabled
    dg_ohem = getattr(dg_train, 'ohem_sampler', None)
    xbd_ohem = getattr(xbd_train, 'ohem_sampler', None)

    for step in pbar:
        if step % 2 == 0:
            # DeepGlobe step
            # ... existing forward/backward ...

            # Update OHEM with loss
            if dg_ohem is not None:
                # Get batch indices (need to track this from dataloader)
                batch_indices = current_dg_batch_indices
                dg_ohem.update_losses(batch_indices, [loss.item()])
        else:
            # xBD step
            # ... existing forward/backward ...

            # Update OHEM with loss
            if xbd_ohem is not None:
                batch_indices = current_xbd_batch_indices
                xbd_ohem.update_losses(batch_indices, [loss.item()])
```

#### Step 4.3: Track Batch Indices
The trickiest part is tracking which sample indices are in each batch. Options:

**Option A: Modify Dataset to Return Indices**
```python
class DeepGlobeDataset(Dataset):
    def __getitem__(self, idx):
        image, mask = self._load_sample(idx)
        return image, mask, idx  # Return index too
```

**Option B: Use Custom Batch Collator**
```python
def ohem_collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    masks = torch.stack([b[1] for b in batch])
    indices = [b[2] for b in batch]
    return images, masks, indices
```

#### Step 4.4: Enable in Config
**File**: `configs/base_config.py`

```python
"ohem": {
    "enabled": True,  # Change from False
    "temperature": 1.0,
    "warmup_batches": 100,
    "eps": 0.1,
},
```

#### Step 4.5: Add Command-Line Flag
**File**: `pilot_train_enhanced.py`

```python
parser.add_argument(
    "--ohem",
    action="store_true",
    help="Enable Online Hard Example Mining"
)
```

### Verification
```bash
python pilot_train_enhanced.py --ohem --epochs 10
```

### Expected Behavior
- First 100 batches use uniform sampling (warmup)
- After warmup, hard samples (high loss) are sampled more frequently
- Log should show OHEM stats: `mean_loss`, `max_loss`, etc.
- Model should converge faster on difficult cases

---

## Implementation Priority

### Phase 1: Quick Wins (Low Effort, High Value)
1. **Advanced Losses** - Just need config change and verify factory function works
2. **TTA** - Add to validation loop, ~50 lines of code

### Phase 2: Medium Effort
3. **Uncertainty MTL Fix** - Requires modifying training loop, ~100 lines of code

### Phase 3: Higher Effort
4. **OHEM Integration** - Requires dataloader modifications, index tracking, ~200 lines of code

---

## Testing Plan

### Unit Tests
```python
# Test advanced losses
def test_advanced_loss():
    from src.losses.losses import create_loss_function
    config = {"loss_type_lc": "advanced", "advanced_losses": {...}}
    loss_fn = create_loss_function("deepglobe", config)
    # Verify all components present
    assert loss_fn.unified_focal is not None
    assert loss_fn.topk_dice is not None
    assert loss_fn.lovasz is not None

# Test uncertainty MTL
def test_uncertainty_mtl_weighting():
    from src.losses.losses import UncertaintyWeightedMTL
    mtl = UncertaintyWeightedMTL(num_tasks=2)
    loss1 = torch.tensor(1.0, requires_grad=True)
    loss2 = torch.tensor(2.0, requires_grad=True)
    combined, info = mtl([loss1, loss2])
    # Verify weights are computed
    assert 'task_0_precision' in info
    assert 'task_1_precision' in info
    # Verify combined loss is differentiable
    combined.backward()

# Test TTA
def test_tta_integration():
    from src.utils.tta import TTAPredictor
    model = DummyModel()
    tta = TTAPredictor(model, augmentations=['identity', 'hflip'])
    x = torch.randn(2, 3, 64, 64)
    probs = tta.predict('deepglobe', x, return_probs=True)
    assert probs.shape == (2, 7, 64, 64)

# Test OHEM
def test_ohem_sampling():
    from src.data.sampling.ohem_sampler import OHEMBatchSampler
    sampler = OHEMBatchSampler(1000, 32, 50, warmup_batches=10)
    # Simulate high loss for samples 0-99
    for i in range(100):
        sampler.update_losses([i], [5.0])
    # Verify hard samples are sampled more
    # ...
```

### Integration Tests
```bash
# Test each enhancement individually
python pilot_train_enhanced.py --loss advanced --epochs 2
python pilot_train_enhanced.py --uncertainty-mtl --epochs 2
python pilot_train_enhanced.py --tta --epochs 2
python pilot_train_enhanced.py --ohem --epochs 2

# Test combinations
python pilot_train_enhanced.py --loss advanced --uncertainty-mtl --tta --epochs 3
```

---

## Risk Assessment

| Enhancement | Risk Level | Mitigation |
|-------------|-----------|------------|
| Advanced Losses | Low | Already tested, just needs activation |
| Uncertainty MTL | Medium | Option B (alternating) is simpler and safer |
| TTA | Low | Only affects validation, no training risk |
| OHEM | Medium | Keep warmup period, can disable if unstable |

---

## Rollback Plan

Each enhancement should be toggleable via config:
- `use_advanced_losses: False`
- `uncertainty_mtl.enabled: False`
- `tta.enabled: False`
- `ohem.enabled: False`

If any enhancement causes issues, disable via config without code changes.

---

## Success Metrics

After integration, validate with full training run:

| Metric | Baseline (Current) | Target (With Enhancements) |
|--------|-------------------|---------------------------|
| DG mIoU | ~0.45 | ~0.50+ |
| xBD IoU Destroyed | ~0.15 | ~0.20+ |
| Combined Score | ~0.35 | ~0.40+ |
| Training Stability | Good | Maintain |
| Memory Usage | ~6GB | <8GB |

---

## Timeline Estimate

| Phase | Tasks | Estimated Time |
|-------|-------|---------------|
| Phase 1 | Advanced Losses + TTA | 2-3 hours |
| Phase 2 | Uncertainty MTL Fix | 3-4 hours |
| Phase 3 | OHEM Integration | 4-6 hours |
| Testing | Full integration tests | 2-3 hours |
| **Total** | | **11-16 hours** |

---

## Next Steps

1. [ ] Implement Phase 1 (Advanced Losses + TTA)
2. [ ] Test Phase 1 with pilot training
3. [ ] Implement Phase 2 (Uncertainty MTL Fix)
4. [ ] Test Phase 2 with pilot training
5. [ ] Implement Phase 3 (OHEM)
6. [ ] Full integration test with all enhancements
7. [ ] Run full training with best configuration
8. [ ] Document final results
