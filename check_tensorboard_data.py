"""Check actual TensorBoard data to debug plotting issues"""
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from pathlib import Path
import glob

# Find latest event file
event_files = glob.glob('runs/**/events.out.tfevents.*', recursive=True)
if not event_files:
    print("No event files found")
    exit(1)

latest = max(event_files, key=lambda p: Path(p).stat().st_mtime)
print(f"Latest event file: {latest}")
print(f"Event directory: {Path(latest).parent}\n")

# Load event data
ea = EventAccumulator(str(Path(latest).parent))
ea.Reload()

tags = ea.Tags().get('scalars', [])
print(f"Found {len(tags)} scalar metrics\n")

# Check training losses
print("=" * 80)
print("TRAINING LOSSES")
print("=" * 80)
for tag in ['train/deepglobe/loss', 'train/xbd/loss']:
    if tag in tags:
        events = ea.Scalars(tag)
        print(f"\n{tag}:")
        print(f"  Total points: {len(events)}")
        print(f"  All values:")
        for e in events:
            print(f"    Step {e.step}: {e.value:.6f}")
    else:
        print(f"\n{tag}: NOT FOUND")

# Check learning rate
print("\n" + "=" * 80)
print("LEARNING RATE")
print("=" * 80)
if 'training/learning_rate' in tags:
    events = ea.Scalars('training/learning_rate')
    print(f"\ntraining/learning_rate:")
    print(f"  Total points: {len(events)}")
    print(f"  All values:")
    for e in events:
        print(f"    Step {e.step}: {e.value:.6f}")
else:
    print("\ntraining/learning_rate: NOT FOUND")

# Check MTL weights
print("\n" + "=" * 80)
print("MTL WEIGHTS")
print("=" * 80)
for tag in ['train/mtl/dg_weight', 'train/mtl/xbd_weight']:
    if tag in tags:
        events = ea.Scalars(tag)
        print(f"\n{tag}:")
        print(f"  Total points: {len(events)}")
        print(f"  All values:")
        for e in events:
            print(f"    Step {e.step}: {e.value:.6f}")
    else:
        print(f"\n{tag}: NOT FOUND")

# Check combined score
print("\n" + "=" * 80)
print("COMBINED SCORE")
print("=" * 80)
if 'val/combined_score' in tags:
    events = ea.Scalars('val/combined_score')
    print(f"\nval/combined_score:")
    print(f"  Total points: {len(events)}")
    print(f"  All values:")
    for e in events:
        print(f"    Step {e.step}: {e.value:.6f}")
else:
    print("\nval/combined_score: NOT FOUND")
