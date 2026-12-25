from __future__ import annotations
from collections import defaultdict
from collections.abc import Iterator, Sequence
import hashlib, json
from operator import index
from typing import Any
import numpy as np
from torch.utils.data import Sampler
FULL_COVERAGE = 'domain_balanced_full_coverage'

class DomainBalancedBatchSampler(Sampler[list[int]]):

    def __init__(self, domain_ids: list[int], *, batch_size_per_domain: int, seed: int, drop_last: bool=True) -> None:
        if batch_size_per_domain <= 0:
            raise ValueError('batch_size_per_domain must be positive')
        self.domain_ids = [int(x) for x in domain_ids]
        self.batch_size_per_domain = int(batch_size_per_domain)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.indices_by_domain: dict[int, list[int]] = defaultdict(list)
        for idx, domain_id in enumerate(self.domain_ids):
            self.indices_by_domain[domain_id].append(idx)
        if not self.indices_by_domain:
            raise ValueError('domain_ids is empty')
        self.domains = sorted(self.indices_by_domain)
        self.num_batches = min((len(indices) // self.batch_size_per_domain for indices in self.indices_by_domain.values()))
        if self.num_batches == 0:
            raise ValueError('Not enough samples for one balanced batch')

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        shuffled_by_domain = {}
        for domain, indices in self.indices_by_domain.items():
            arr = np.array(indices, dtype=np.int64)
            rng.shuffle(arr)
            shuffled_by_domain[domain] = arr.tolist()
        for batch_idx in range(self.num_batches):
            batch: list[int] = []
            for domain in self.domains:
                start = batch_idx * self.batch_size_per_domain
                end = start + self.batch_size_per_domain
                batch.extend(shuffled_by_domain[domain][start:end])
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.num_batches

def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a non-negative integer')
    try:
        result = index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a non-negative integer') from exc
    if result < 0:
        raise ValueError(f'{name} must be a non-negative integer')
    return result

class DomainBalancedScheduleBatchSampler(Sampler[list[int]]):
    """Equal domain quotas and full source coverage in each uncapped epoch.

    An epoch has ceil(max_domain_size / batch_size_per_domain) full batches.
    Each domain draws without replacement until its pool is exhausted, then
    reshuffles and cycles. Repeated samples within a batch are avoided whenever
    the domain contains at least batch_size_per_domain distinct samples.

    Iteration is a pure function of seed, epoch and the ordered source domains.
    It does not advance epoch or recovery state, including under prefetching.
    A caller may restore an explicitly committed batch offset via state_dict.
    Dataset identities should be bound with the source manifest fingerprint.
    """

    def __init__(self, domain_ids: Sequence[int], *, batch_size_per_domain: int, seed: int, epoch: int=0, source_fingerprint: str='') -> None:
        self.batch_size_per_domain = _nonnegative_int(batch_size_per_domain, 'batch_size_per_domain')
        if not self.batch_size_per_domain:
            raise ValueError('batch_size_per_domain must be positive')
        self.seed = _nonnegative_int(seed, 'seed')
        self.domain_ids = tuple((index(d) for d in domain_ids))
        grouped: dict[int, list[int]] = defaultdict(list)
        for position, domain in enumerate(self.domain_ids):
            grouped[domain].append(position)
        if not grouped:
            raise ValueError('domain_ids is empty')
        self.domains = tuple(sorted(grouped))
        self.indices_by_domain = {d: tuple(grouped[d]) for d in self.domains}
        largest = max(map(len, self.indices_by_domain.values()))
        self.num_batches = (largest + self.batch_size_per_domain - 1) // self.batch_size_per_domain
        self.source_fingerprint = str(source_fingerprint)
        identity = {
            'policy': FULL_COVERAGE,
            'version': 1,
            'domain_ids': self.domain_ids,
            'batch_size_per_domain': self.batch_size_per_domain,
            'seed': self.seed,
            'source_fingerprint': self.source_fingerprint,
            'rng': 'numpy.PCG64/SeedSequence',
            'numpy_version': np.__version__,
        }
        self.identity_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.set_epoch(epoch)

    def set_epoch(self, epoch: int, *, start_batch: int=0) -> None:
        epoch = _nonnegative_int(epoch, 'epoch')
        start_batch = _nonnegative_int(start_batch, 'start_batch')
        if start_batch > self.num_batches:
            raise ValueError('start_batch exceeds the epoch length')
        self.epoch, self.start_batch = (epoch, start_batch)

    def _domain_batches(self, domain: int, position: int) -> Iterator[list[int]]:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.epoch, 0, position])))
        indices = self.indices_by_domain[domain]
        pool: list[int] = []
        cursor = 0
        for _ in range(self.num_batches):
            batch: list[int] = []
            while len(batch) < self.batch_size_per_domain:
                if cursor == len(pool):
                    pool = rng.permutation(indices).tolist()
                    if batch and len(indices) >= self.batch_size_per_domain:
                        used = set(batch)
                        pool = [i for i in pool if i not in used] + [i for i in pool if i in used]
                    cursor = 0
                take = min(self.batch_size_per_domain - len(batch), len(pool) - cursor)
                batch.extend(pool[cursor:cursor + take])
                cursor += take
            yield batch

    def __iter__(self) -> Iterator[list[int]]:
        streams = [self._domain_batches(d, i) for i, d in enumerate(self.domains)]
        mixing = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.epoch, 1])))
        for batch_number in range(self.num_batches):
            batch = [item for stream in streams for item in next(stream)]
            mixing.shuffle(batch)
            if batch_number >= self.start_batch:
                yield batch

    def __len__(self) -> int:
        return self.num_batches - self.start_batch

    def state_dict(self, *, next_batch: int | None=None) -> dict[str, Any]:
        """Use the last committed offset, never the DataLoader prefetch position."""
        offset = self.start_batch if next_batch is None else _nonnegative_int(next_batch, 'next_batch')
        if offset > self.num_batches:
            raise ValueError('next_batch exceeds the epoch length')
        return {
            'schema': 'domain_balanced_schedule.state.v1',
            'identity_sha256': self.identity_sha256,
            'epoch': self.epoch,
            'next_batch': offset,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get('schema') != 'domain_balanced_schedule.state.v1' or state.get('identity_sha256') != self.identity_sha256:
            raise ValueError('Sampling schedule recovery identity mismatch')
        self.set_epoch(state['epoch'], start_batch=state['next_batch'])

    def describe(self) -> dict[str, Any]:
        return {
            'policy': FULL_COVERAGE,
            'version': 1,
            'seed': self.seed,
            'epoch': self.epoch,
            'identity_sha256': self.identity_sha256,
            'source_fingerprint': self.source_fingerprint,
            'rng': 'numpy.PCG64/SeedSequence',
            'numpy_version': np.__version__,
            'batch_size_per_domain': self.batch_size_per_domain,
            'effective_batch_size': self.batch_size_per_domain * len(self.domains),
            'total_epoch_batches': self.num_batches,
            'start_batch': self.start_batch,
            'domain_sizes': {str(d): len(self.indices_by_domain[d]) for d in self.domains},
            'draws_per_domain_in_full_epoch': self.num_batches * self.batch_size_per_domain,
            'full_coverage_requires_uncapped_epoch': True,
        }

def build_sampler(domain_ids, *, batch_size_per_domain, seed, epoch, policy=FULL_COVERAGE, source_fingerprint=''):
    if policy == 'fixed_subset':
        return DomainBalancedBatchSampler(domain_ids, batch_size_per_domain=batch_size_per_domain, seed=seed)
    if policy == FULL_COVERAGE:
        return DomainBalancedScheduleBatchSampler(domain_ids, batch_size_per_domain=batch_size_per_domain, seed=seed, epoch=epoch, source_fingerprint=source_fingerprint)
    raise ValueError(f'Unknown sampling policy: {policy}')
