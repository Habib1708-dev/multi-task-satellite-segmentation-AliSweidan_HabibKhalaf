# src/data/sampling/bucket_sampler.py
"""
Bucket-based batch sampler for xBD dataset.

Implements 3-bucket smart sampling (empty / building / damage) with optional
destroyed boost to ensure balanced representation in training batches.
"""

import torch
from torch.utils.data import Sampler
from typing import List, Optional
import random


class BucketBatchSampler(Sampler):
    """Batch sampler that enforces fixed ratio across buckets.
    
    Produces batches with a specified ratio of samples from:
    - empty_tiles: building_pixels == 0 (classes 1..4 all zero)
    - building_tiles: building_pixels > 0 but damage_pixels == 0
    - damage_tiles: any of classes 2/3/4 > 0
    
    Optionally oversamples destroyed tiles (class 4 > 0) within the damage bucket.
    
    Args:
        empty_idx: List of dataset indices for empty tiles
        building_idx: List of dataset indices for building tiles
        damage_idx: List of dataset indices for damage tiles
        destroyed_idx: Optional list of dataset indices for destroyed tiles (subset of damage_idx)
        batch_size: Number of samples per batch
        empty_frac: Fraction of batch from empty bucket (default: 0.10)
        building_frac: Fraction of batch from building bucket (default: 0.55)
        damage_frac: Fraction of batch from damage bucket (default: 0.35)
        destroyed_boost: Fraction of damage picks that come from destroyed subset (default: 0.5)
        steps_per_epoch: Number of batches per epoch
        generator: Optional torch.Generator for reproducibility
    """
    
    def __init__(
        self,
        empty_idx: List[int],
        building_idx: List[int],
        damage_idx: List[int],
        destroyed_idx: Optional[List[int]] = None,
        batch_size: int = 8,
        empty_frac: float = 0.10,
        building_frac: float = 0.55,
        damage_frac: float = 0.35,
        destroyed_boost: float = 0.5,
        steps_per_epoch: Optional[int] = None,
        generator: Optional[torch.Generator] = None
    ):
        # Validate fractions sum to ~1.0 (allow small floating point errors)
        total_frac = empty_frac + building_frac + damage_frac
        if abs(total_frac - 1.0) > 1e-6:
            raise ValueError(
                f"Bucket fractions must sum to 1.0, got {total_frac}: "
                f"empty={empty_frac}, building={building_frac}, damage={damage_frac}"
            )
        
        # Validate destroyed_boost
        if not 0.0 <= destroyed_boost <= 1.0:
            raise ValueError(f"destroyed_boost must be in [0, 1], got {destroyed_boost}")
        
        # Store bucket indices
        self.empty_idx = empty_idx
        self.building_idx = building_idx
        self.damage_idx = damage_idx
        self.destroyed_idx = destroyed_idx if destroyed_idx is not None else []
        
        # Validate destroyed_idx is subset of damage_idx
        if self.destroyed_idx:
            destroyed_set = set(self.destroyed_idx)
            damage_set = set(self.damage_idx)
            if not destroyed_set.issubset(damage_set):
                raise ValueError(
                    "destroyed_idx must be a subset of damage_idx. "
                    f"Found {len(destroyed_set - damage_set)} indices in destroyed_idx but not in damage_idx"
                )
        
        # Store parameters
        self.batch_size = batch_size
        self.empty_frac = empty_frac
        self.building_frac = building_frac
        self.damage_frac = damage_frac
        self.destroyed_boost = destroyed_boost
        self.generator = generator
        
        # Compute per-batch counts using largest remainder method
        # This ensures fair allocation even for small fractions (e.g., empty_frac=0.10 with batch_size=8)
        raw_empty = batch_size * empty_frac
        raw_building = batch_size * building_frac
        raw_damage = batch_size * damage_frac
        
        # Take floors
        empty = int(raw_empty)
        building = int(raw_building)
        damage = int(raw_damage)
        
        # Compute remaining slots
        remaining = batch_size - (empty + building + damage)
        
        # Compute fractional remainders once (before allocation)
        rem_empty = raw_empty - empty
        rem_building = raw_building - building
        rem_damage = raw_damage - damage
        
        # Build bucket list with (name, remainder, priority) for sorting
        # Priority: damage=3, building=2, empty=1 (higher priority wins ties)
        buckets = [
            ("damage", rem_damage, 3),
            ("building", rem_building, 2),
            ("empty", rem_empty, 1),
        ]
        
        # Sort by (remainder descending, priority descending)
        # This ensures largest remainders get allocated first, with tie-break favoring damage > building > empty
        buckets.sort(key=lambda x: (x[1], x[2]), reverse=True)
        
        # Allocate remaining slots by cycling through sorted buckets
        for i in range(remaining):
            bucket_name = buckets[i % len(buckets)][0]
            if bucket_name == "empty":
                empty += 1
            elif bucket_name == "building":
                building += 1
            elif bucket_name == "damage":
                damage += 1
        
        # Set final counts
        self.empty_per_batch = empty
        self.building_per_batch = building
        self.damage_per_batch = damage
        
        # Verify counts sum exactly to batch_size
        assert self.empty_per_batch + self.building_per_batch + self.damage_per_batch == batch_size, \
            f"Bucket counts must sum to batch_size: {self.empty_per_batch} + {self.building_per_batch} + {self.damage_per_batch} != {batch_size}"
        
        # Validate we have enough samples in each bucket
        if len(self.empty_idx) == 0 and self.empty_per_batch > 0:
            raise ValueError(
                f"empty_per_batch={self.empty_per_batch} but empty_idx is empty. "
                "Either provide empty samples or set empty_frac=0.0"
            )
        if len(self.building_idx) == 0 and self.building_per_batch > 0:
            raise ValueError(
                f"building_per_batch={self.building_per_batch} but building_idx is empty. "
                "Either provide building samples or set building_frac=0.0"
            )
        if len(self.damage_idx) == 0 and self.damage_per_batch > 0:
            raise ValueError(
                f"damage_per_batch={self.damage_per_batch} but damage_idx is empty. "
                "Either provide damage samples or set damage_frac=0.0"
            )
        
        # Set steps_per_epoch
        if steps_per_epoch is None:
            # Default: estimate based on dataset size
            total_samples = len(empty_idx) + len(building_idx) + len(damage_idx)
            steps_per_epoch = max(1, total_samples // batch_size)
        
        self.steps_per_epoch = steps_per_epoch
        
        # Create non-destroyed damage indices (for destroyed boost logic)
        # Use set for faster lookup when destroyed_idx is large
        if self.destroyed_idx:
            destroyed_set = set(self.destroyed_idx)
            self.non_destroyed_damage_idx = [idx for idx in self.damage_idx if idx not in destroyed_set]
            
            # Debug sanity check: verify destroyed_idx is subset of damage_idx (already validated above)
            # and compute destroyed ratio
            destroyed_ratio_in_damage = len(self.destroyed_idx) / max(1, len(self.damage_idx))
            print(f"    [BucketSampler] Destroyed ratio in damage bucket: {destroyed_ratio_in_damage:.3f} "
                  f"({len(self.destroyed_idx)}/{len(self.damage_idx)})")
        else:
            self.non_destroyed_damage_idx = self.damage_idx.copy()
    
    def __iter__(self):
        """Generate batches with bucket ratios."""
        for _ in range(self.steps_per_epoch):
            batch_indices = []
            
            # Sample from empty bucket (with replacement if needed)
            if self.empty_per_batch > 0 and len(self.empty_idx) > 0:
                empty_samples = self._sample_with_replacement(
                    self.empty_idx, 
                    self.empty_per_batch
                )
                batch_indices.extend(empty_samples)
            
            # Sample from building bucket (with replacement if needed)
            if self.building_per_batch > 0 and len(self.building_idx) > 0:
                building_samples = self._sample_with_replacement(
                    self.building_idx,
                    self.building_per_batch
                )
                batch_indices.extend(building_samples)
            
            # Sample from damage bucket (with destroyed boost)
            if self.damage_per_batch > 0 and len(self.damage_idx) > 0:
                damage_samples = self._sample_damage_with_boost(self.damage_per_batch)
                batch_indices.extend(damage_samples)
            
            # Ensure batch has exactly batch_size indices (handle rounding)
            while len(batch_indices) < self.batch_size:
                # Fill remaining slots from largest available bucket
                if len(self.empty_idx) > 0:
                    batch_indices.append(self._sample_one(self.empty_idx))
                elif len(self.building_idx) > 0:
                    batch_indices.append(self._sample_one(self.building_idx))
                elif len(self.damage_idx) > 0:
                    batch_indices.append(self._sample_one(self.damage_idx))
                else:
                    break  # No more samples available
            
            # Trim if we somehow exceeded batch_size
            batch_indices = batch_indices[:self.batch_size]
            
            yield batch_indices
    
    def _sample_damage_with_boost(self, n: int) -> List[int]:
        """Sample from damage bucket with destroyed boost using probabilistic method.
        
        For each of the n samples:
        - With probability destroyed_boost, pick from destroyed_idx (if non-empty)
        - Else pick from non_destroyed_damage_idx (if non-empty)
        - If one list is empty, fall back to the other.
        
        This ensures destroyed_boost works correctly even for small n (e.g., n=1).
        
        Args:
            n: Number of samples to draw
        
        Returns:
            List of exactly n indices from damage bucket
        """
        if n == 0:
            return []
        
        samples = []
        
        # Check availability of both subsets
        has_destroyed = len(self.destroyed_idx) > 0
        has_non_destroyed = len(self.non_destroyed_damage_idx) > 0
        
        # If neither subset is available, fall back to all damage
        if not has_destroyed and not has_non_destroyed:
            if len(self.damage_idx) > 0:
                return self._sample_with_replacement(self.damage_idx, n)
            else:
                return []
        
        # If only one subset is available, use it for all samples
        if not has_destroyed:
            return self._sample_with_replacement(self.non_destroyed_damage_idx, n)
        if not has_non_destroyed:
            return self._sample_with_replacement(self.destroyed_idx, n)
        
        # Both subsets available: use probabilistic sampling
        for _ in range(n):
            # Generate random float in [0, 1)
            if self.generator is not None:
                # Use torch generator for reproducibility
                rand_val = torch.rand(1, generator=self.generator).item()
            else:
                # Use Python random
                rand_val = random.random()
            
            # With probability destroyed_boost, pick from destroyed
            if rand_val < self.destroyed_boost:
                samples.append(self._sample_one(self.destroyed_idx))
            else:
                samples.append(self._sample_one(self.non_destroyed_damage_idx))
        
        return samples
    
    def _sample_with_replacement(self, indices: List[int], n: int) -> List[int]:
        """Sample n indices with replacement.
        
        Args:
            indices: List of indices to sample from
            n: Number of samples
        
        Returns:
            List of sampled indices
        """
        if n == 0 or len(indices) == 0:
            return []
        
        if self.generator is not None:
            # Use torch generator for reproducibility
            # Convert to tensor for random choice
            indices_tensor = torch.tensor(indices, dtype=torch.long)
            # Generate random indices
            rand_indices = torch.randint(
                0, len(indices), (n,), generator=self.generator
            )
            sampled = indices_tensor[rand_indices].tolist()
        else:
            # Use Python random
            sampled = random.choices(indices, k=n)
        
        return sampled
    
    def _sample_one(self, indices: List[int]) -> int:
        """Sample a single index.
        
        Args:
            indices: List of indices to sample from
        
        Returns:
            Single sampled index
        """
        if self.generator is not None:
            idx = torch.randint(0, len(indices), (1,), generator=self.generator).item()
            return indices[idx]
        else:
            return random.choice(indices)
    
    def __len__(self) -> int:
        """Return number of batches per epoch."""
        return self.steps_per_epoch
