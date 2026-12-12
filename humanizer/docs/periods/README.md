# Period commitments (D-57)

Each period's seed is `H(secret || blockhash(B))`. The commitment `c = H(secret)` is published first;
B is a finney block produced after it. The secret is revealed with the period.

From the second period on, the rotation (`scripts/rotate_period.py`, `period/lifecycle.py`) does this by
itself. When period t starts, it publishes the next commitment together with the seed block B, about
half a day before t ends: `GET <evaluator>/v1/periods` serves `schedule.json`, and a copy goes to the
public HF repo when one is configured. After B is final, the next period is built, and its Merkle root
is added to the schedule. When t closes, it is revealed under `GET <evaluator>/v1/periods/<id>/`.
Check a reveal with `python scripts/verify_period.py --url <evaluator>/v1/periods/<id> --notary <address>`.

## Notary remarks on chain

The API and the HF copy only show what we say. The chain shows *when*. Twice per period a dedicated
notary wallet (it holds only fees, not the owner's key) posts `System.remark_with_event` on finney:

    sn32-humanizer/1 {"commitment":"<H(secret)>","kind":"commitment","netuid":32,"period":"p2","seed_block":B}
    sn32-humanizer/1 {"block_hash":"<hash of B>","kind":"merkle_root","merkle_root":"<root>","n_items":484,"netuid":32,"period":"p2"}

The schedule records the block of each remark. `verify_period.py` finds both in those blocks' bodies
on a public archive node, checks that they are signed by the notary address, that the commitment's
block is before B, and that the Merkle root's block is before the first evaluation of the period. A
commitment whose remark misses B is abandoned openly (it stays in the schedule under `abandoned`, with
the reason) and a new one is published.

Notary address: `5D76hDgEK6VT3y9XChyWTQUVqSmJEftiCGtxfGBrnnYTjkwH` (the same key on finney and testnet).

The first period, built by hand, has no remarks: its commitment is the row below.

Hand-built periods:

| Period | n | c = H(secret) | Published | Block B |
|---|---|---|---|---|
| p1 | 500 (484 built) | `b0c54ac31365568505794c7325785b930c278e035a248e52a54290bd0c1238d1` | 2026-11-17 | 9526464 |

## Rebuilding a built, not started period with an inherited language

Use case: p4 was built English-only (config without `languages`) and its texts were already scored; Arabic is
added now (`configs/period.json` `languages`: en 0.5 / ar 0.5). A plain rebuild would re-draw every English
item and pay again for generation, facts, the detectors on English H and the king's rescore. Instead the
built p4 is **abandoned** and the rebuild **inherits** its English part verbatim (`period/inherit.py`):

- English: the old items, slots, topics, generated texts, facts and human reference ids, unchanged (only the
  `lang: "en"` tags a mixed build sets are added). English keeps its built count (never halved).
- Arabic: drawn from the **new** seed exactly as a full build draws it (`lang_seed(seed, "ar")`), with
  `round(N_en * share_ar / share_en)` slots (0.5/0.5: as many as English); `--n` is ignored.
- The new Merkle root covers every item and human id of both languages and is notarized as usual. The new
  manifest's `inherited.en` names the old commitment, seed block and Merkle root.
- Sound because: the old English part was drawn from a seed committed before its block and never revealed
  or evaluated (the period never started); the choice to inherit is published with the new commitment
  (`inherits` in the schedule record), before the new seed block; the reveal publishes the old secret too
  (`inherited.en.secret.hex`) and `verify_period.py` recomputes the old Merkle root from the inherited
  items. The old secret stays private until then (it would tell which human texts form the English H).
- Ids and layout: an inherited item looks exactly like an English item of a fresh mixed build, items come
  in the same order (English, then Arabic); a collision of an inherited id with a fresh one fails the build.

What the rebuild still pays: OpenRouter for the Arabic generation, topics and facts only; the detectors on
the Arabic human texts only (English H hits `var/detector_cache.sqlite`: same text, same sha256) plus the
usual canaries; the king: a Lium pod on the Arabic items, and the judges and detectors on his Arabic
outputs. With `--reuse-king-outputs` his English outputs from the old p4 run are replayed (judge and
detector caches answer for them; the run is skipped when the king changed since). Without it the king runs
on every item with the new harness seed: new English outputs, paid again unless identical.

Commands (run by the owner; prod: `/srv/humeval` = `/mnt/HC_Volume_107517418/humeval`, check with
`readlink -f /srv/humeval`). The rebuild needs the code of this change and the config with `languages`,
and the Arabic pool named there in `var/`.

    # 0. the state: next must be p4, built, not started; p3 current. p4/READY present (its king run done)
    sudo -u humeval bash -c 'set -a; . /etc/humeval/humeval.env; cd /srv/humeval/humanizer_eval && \
        .venv/bin/python scripts/rotate_period.py --status'
    ls -la /srv/humeval/var/periods/p4 /srv/humeval/var/intake/periods/p4
    # 1. no rotation pass meanwhile; a copy of the state
    sudo systemctl stop humeval-rotate.timer
    sudo -u humeval cp -a /srv/humeval/var/periods/schedule.json /srv/humeval/var/periods/schedule.json.before-p4-rebuild
    # 2. deploy the code and configs/period.json with "languages" (git pull as usual); check the pools:
    sudo -u humeval bash -c 'cd /srv/humeval/humanizer_eval && .venv/bin/python -c "import json; \
        from humanizer_eval.period.pool_adapter import pool_names; \
        print(pool_names(json.load(open(\"configs/period.json\"))))"'
    # 3. abandon p4 and publish the new commitment in the same pass (with the unit's own arguments, so the
    #    notary remark lands before the new seed block, ~10 min ahead when p3 ends within 12 h)
    sudo -u humeval bash -c 'set -a; . /etc/humeval/humeval.env; cd /srv/humeval/humanizer_eval && \
        .venv/bin/python scripts/rotate_period.py --state /srv/humeval/var/intake $HUMEVAL_ROTATE_ARGS \
        --abandon-built "add Arabic (design 08): rebuilt, English part inherited" --inherit en --reuse-king-outputs'
    # 4. the server drops what it holds of the old p4 (it also notices the new manifest by itself)
    sudo systemctl restart humeval-intake
    # 5. the timer builds p4 once the new seed block is final, the server loads it and re-runs the king
    sudo systemctl start humeval-rotate.timer

Step 3 moves `var/periods/p4` to `var/periods/.p4.abandoned-<time>` and `var/intake/periods/p4` (the old
king run) next to it in `var/intake/periods/`, writes `var/periods/.p4.inherit.json` (private) and keeps the
old record under `abandoned` in the schedule. Check afterwards: `--status` shows `p4` with `inherits` and
a new commitment; after the build, `var/periods/p4/manifest.json` has `inherited.en` and `lang_counts`
`{"en": N, "ar": N}`. Never delete the abandoned directory: its secret is published with p4's reveal.
By hand (no rotation): `build_period.py ... --inherit en=var/periods/.p4.abandoned-<time>`.
