import json
import logging
import random
import time
from abc import abstractmethod
from pathlib import Path

import bittensor as bt
import numpy as np
from datasets import load_dataset
from collections.abc import Iterator

from detection.validator.cc_dataset import CCDataset, get_2023_dumps
from neurons.miners.deberta_classifier import DebertaClassifier

PILE_COUNT = 80
CC_COUNT = 40
PILE_PROB = PILE_COUNT / (PILE_COUNT + CC_COUNT)


class TextDataset(Iterator):
    def __init__(self, max_prompt_len, text_field):
        super().__init__()
        self.max_prompt_len = max_prompt_len
        self.text_field = text_field
        self.name = 'CommonCrawlDataset' if text_field == 'raw_content' else 'PileDataset'
        self.dataset = self.init_dataset()

    @abstractmethod
    def get_iter(self):
        ...

    def filter_rules_pass(self, prompt, completion):
        if random.random() > 0.01:
            return False
        return True

    def init_dataset(self):
        try:
            dataset = self.get_iter()
            return dataset
        except Exception as e:
            bt.logging.error("Got exception during {} dataset initializing: {}, retrying...".format(self.name, e))
            time.sleep(60)
            return self.init_dataset()

    def __next__(self):
        while True:
            try:
                el = next(self.dataset)
                el[self.text_field] = el[self.text_field].replace('\x00', '')

                document_text = el[self.text_field][:int(self.max_prompt_len * 1.25)]
                context_len = int(len(document_text) * np.random.uniform(0.25, 0.75))
                prompt = document_text[:context_len]
                completion = el[self.text_field][context_len:]

                if not self.filter_rules_pass(prompt, completion):
                    continue

                return {'prompt': prompt, 'real_completion': completion}
            except Exception as e:
                if type(e) == StopIteration:
                    bt.logging.info(f'{self.name} with ended: reinitializing it')
                else:
                    bt.logging.error("Got exception during loading data from {}, reinitializing it: {}".format(self.name, e))
                    bt.logging.exception(e)

                self.dataset = self.init_dataset()
                continue


class PileDataset(TextDataset):
    def __init__(self, max_prompt_len):
        super().__init__(max_prompt_len, 'text')

    def get_iter(self):
        seed = int(time.time())
        dataset = iter(
            load_dataset("monology/pile-uncopyrighted", streaming=True)['train'].shuffle(
                seed=seed, buffer_size=100000
            )
        )
        return dataset


class PileShardDataset(TextDataset):
    """Pile documents from a ``PileShardPool`` (the period builder): drawn uniformly from whole shards chosen
    by the period's seed, not from a shard's head as the online stream above. The pool is already a uniform
    sample, so no 1% thinning; its errors are not retried (a broken download must fail the build)."""

    def __init__(self, max_prompt_len, pool):
        self.pool = pool
        super().__init__(max_prompt_len, 'text')

    def get_iter(self):
        return iter(self.pool)

    def init_dataset(self):
        return self.get_iter()

    def filter_rules_pass(self, prompt, completion):
        return True

    def __next__(self):
        el = next(self.dataset)
        text = el[self.text_field].replace('\x00', '')
        document_text = text[:int(self.max_prompt_len * 1.25)]
        context_len = int(len(document_text) * np.random.uniform(0.25, 0.75))
        return {'prompt': document_text[:context_len], 'real_completion': text[context_len:]}


def _pile(max_prompt_len, pile_pool):
    return PileShardDataset(max_prompt_len, pile_pool) if pile_pool is not None else PileDataset(max_prompt_len)


class CommonCrawlDataset(TextDataset):
    def __init__(self, max_prompt_len):
        self.dumps_2023 = get_2023_dumps()
        logging.info(f"Found {len(self.dumps_2023)} dumps from 2023: {self.dumps_2023}")
        super().__init__(max_prompt_len, 'raw_content')

    def get_iter(self):
        seed = int(time.time())
        random.seed(seed)
        logging.info('Using seed {}'.format(seed))
        dataset = CCDataset(
            dumps=self.dumps_2023,
            num_segments=10,
            lang_model=Path("cc_net/bin/lid.bin"),
            lm_dir=Path("cc_net/data/lm_sp/"),
            lang_whitelist=['en'],
            lang_threshold=0.5,
            min_len=300,
            cache_dir=None,
            tmp_dir=Path("cc_net/tmp_segments"),
        )
        return dataset

    def filter_rules_pass(self, prompt, completion):
        if random.random() > 0.1:
            return False
        return True


class HumanDataset(Iterator):
    def __init__(self, max_prompt_len=1500, pile_pool=None):
        super().__init__()
        self.pile_dataset = _pile(max_prompt_len, pile_pool)
        self.common_crawl = CommonCrawlDataset(max_prompt_len)

    def __next__(self) -> dict:
        res = {}
        if random.random() < PILE_PROB:
            el = next(self.pile_dataset)
            res['data_source'] = 'pile'
        else:
            el = next(self.common_crawl)
            res['data_source'] = 'common_crawl'

        res['text'] = el['real_completion']
        return res


class PromptDataset(Iterator):
    def __init__(self, max_prompt_len=1500, pile_pool=None):
        super().__init__()
        self.pile_dataset = _pile(max_prompt_len, pile_pool)
        self.common_crawl = CommonCrawlDataset(max_prompt_len)
        self.max_prompt_len = max_prompt_len

    def __next__(self) -> dict:
        while True:
            res = {}
            if random.random() < PILE_PROB:
                el = next(self.pile_dataset)
                res['data_source'] = 'pile'
            else:
                el = next(self.common_crawl)
                res['data_source'] = 'common_crawl'

            if len(el['prompt']) > self.max_prompt_len:
                bt.logging.info("Prompt has len {}, truncating it to {} chars".format(len(el['prompt']), self.max_prompt_len))

            res['prompt'] = el["prompt"][:self.max_prompt_len]
            if res['prompt'].strip():
                return res


if __name__ == '__main__':
    dataset = HumanDataset()
    print(next(dataset))

    dataset = PromptDataset()
    for i in range(2):
        print(next(dataset))
