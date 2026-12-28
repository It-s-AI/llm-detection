# The MIT License (MIT)
# Copyright © 2024 It's AI 

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
import copy
import os.path

import numpy as np
import torch
import asyncio
import threading
import bittensor as bt

from typing import List
from traceback import print_exception

from detection.base.neuron import BaseNeuron
from detection.validator.humanizer_mechanism import (
    DEFAULT_PUBLIC_KEY, DEFAULT_URLS, DETECTOR_PUBLIC_KEY, DETECTOR_SHARE, DETECTOR_URLS, HUMANIZER_SHARE,
    KingsLeaderboard, burn_uid, combine, detector_leaderboard
)
from detection import (
    __version__, WANDB_PROJECT,
    WANDB_ENTITY, MAX_RUN_STEPS_PER_WANDB_RUN
)

import datetime as dt
import wandb
import time

import json


class BaseValidatorNeuron(BaseNeuron):
    """
    Base class for Bittensor validators. Your validator should inherit from this class.
    """
    neuron_type: str = "ValidatorNeuron"

    def __init__(self, config=None):
        super().__init__(config=config)
        # Save a copy of the hotkeys to local memory.
        self.wandb_run = None
        self.hotkeys = copy.deepcopy(self.metagraph.hotkeys)

        # Init KeyPair to sign messages to wandb
        self.keypair = self.wallet.hotkey

        # Set up initial scoring weights for validation
        bt.logging.info("Building validation weights.")

        # Instead of loading zero weights we take latest weights from the previous run
        # If it is first run for validator then it will be filled with zeros
        # weight_metagraph = self.subtensor.metagraph(self.config.netuid, lite=False)
        # self.scores = torch.FloatTensor(weight_metagraph.W[self.uid])

        self.scores = torch.zeros(len(self.hotkeys), dtype=torch.float32)
        self.counter = torch.zeros(len(self.hotkeys), dtype=torch.float32)
        self.has_enough_stake = torch.ones(len(self.hotkeys), dtype=torch.float32)
        try:  # not used for v5 weights: an RPC error must not stop the validator from starting
            self.update_has_enough_stake()
        except Exception as e:
            bt.logging.warning(f"stake lookup failed at startup: {e}")

        self.default_score_value = 0
        if os.path.exists(self.config.neuron.full_path + "/state.pt"):
            try:  # legacy scores only (not used for v5 weights): a bad file must not stop the validator
                self.load_state()
            except Exception as e:
                bt.logging.warning(f"state.pt could not be loaded, starting without it: {e}")

        # Init sync with the network. Updates the metagraph.
        self.sync()

        # Serve axon to enable external connections.
        if not self.config.neuron.axon_off:
            self.serve_axon()
        else:
            bt.logging.warning("axon off, not serving ip to chain.")

        try:  # telemetry only: W&B down at boot must not stop the weights (log_weights starts a run later)
            self.new_wandb_run()
        except Exception as e:
            self.wandb_run = None
            bt.logging.warning(f"wandb init failed, continuing without it: {e}")
        # Create asyncio event loop to manage async tasks.
        self.loop = asyncio.get_event_loop()

        # Instantiate runners
        self.should_exit: bool = False
        self.is_running: bool = False
        self.thread: threading.Thread = None
        self.lock = asyncio.Lock()

    def serve_axon(self):
        """Serve axon to enable external connections."""

        bt.logging.info("serving ip to chain...")
        try:
            self.axon = bt.Axon(wallet=self.wallet, config=self.config)
            # self.axon = bt.Axon(wallet=self.wallet, config=self.config

            try:
                self.subtensor.serve_axon(
                    netuid=self.config.netuid,
                    axon=self.axon,
                )
                bt.logging.info(
                    f"Running validator {self.axon} on network: {self.config.subtensor.chain_endpoint} with netuid: {self.config.netuid}"
                )
            except Exception as e:
                bt.logging.error(f"Failed to serve Axon with exception: {e}")
                pass

        except Exception as e:
            bt.logging.error(
                f"Failed to create Axon initialize with exception: {e}"
            )
            pass

    def run(self):
        """
        Initiates and manages the main loop for the miner on the Bittensor network. The main loop handles graceful shutdown on keyboard interrupts and logs unforeseen errors.

        This function performs the following primary tasks:
        1. Check for registration on the Bittensor network.
        2. Periodically resynchronizes with the chain; updating the metagraph with the latest network state and
           setting the weights of the two competitions (v5: the validator no longer queries the miners).

        Note:
            - The function leverages the global configurations set during the initialization of the miner.
            - The miner's axon serves as its interface to the Bittensor network, handling incoming and outgoing requests.

        Raises:
            KeyboardInterrupt: If the miner is stopped by a manual interruption.
            Exception: For unforeseen errors during the miner's operation, which are logged for diagnosis.
        """

        # The registration check and the first sync run inside the loop's guarded step: an RPC error at
        # start (a node still catching up after a restart) is retried there instead of ending the thread.
        bt.logging.info("Validator starting")

        # This loop maintains the validator's operations until intentionally stopped. v5: no queries to the
        # miners any more (the online detection mechanism is retired); the loop only syncs the metagraph and
        # sets the weights of the two competitions (``competition_weights``) every epoch.
        try:
            while True:
                # Check if we should exit.
                if self.should_exit:
                    break

                # One RPC error (the block number, the registration check) must not end the loop: the
                # process would stay alive and never set weights again.
                try:
                    bt.logging.info(f"step({self.step}) block({self.block})")

                    # Sync metagraph and potentially set weights.
                    self.sync()
                except Exception as err:
                    bt.logging.error(f"validator step failed (retried next loop): {err}")
                    bt.logging.debug(print_exception(type(err), err, err.__traceback__))

                self.step += 1
                for _ in range(max(1, int(self.config.neuron.loop_sleep_s))):
                    if self.should_exit:
                        break
                    time.sleep(1)

        # If someone intentionally stops the validator, it'll safely terminate operations.
        except KeyboardInterrupt:
            if self.wandb_run:
                print("Finishing wandb service...")
                self.wandb_run.finish()
            self.axon.stop()
            bt.logging.success("Validator killed by keyboard interrupt.")
            exit()

        # In case of unforeseen errors, the validator will log the error and continue operations.
        except Exception as err:
            bt.logging.error("Error during validation", str(err))
            bt.logging.debug(
                print_exception(type(err), err, err.__traceback__)
            )

    def run_in_background_thread(self):
        """
        Starts the validator's operations in a background thread upon entering the context.
        This method facilitates the use of the validator in a 'with' statement.
        """
        if not self.is_running:
            bt.logging.debug("Starting validator in background thread.")
            self.should_exit = False
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
            self.is_running = True
            bt.logging.debug("Started")

    def stop_run_thread(self):
        """
        Stops the validator's operations that are running in the background thread.
        """
        if self.is_running:
            bt.logging.debug("Stopping validator in background thread.")
            if self.wandb_run:
                print("Finishing wandb service...")
                self.wandb_run.finish()
            self.should_exit = True
            self.thread.join(5)
            self.is_running = False
            bt.logging.debug("Stopped")

    def __enter__(self):
        self.run_in_background_thread()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Stops the validator's background operations upon exiting the context.
        This method facilitates the use of the validator in a 'with' statement.

        Args:
            exc_type: The type of the exception that caused the context to be exited.
                      None if the context was exited without an exception.
            exc_value: The instance of the exception that caused the context to be exited.
                       None if the context was exited without an exception.
            traceback: A traceback object encoding the stack trace.
                       None if the context was exited without an exception.
        """
        if self.is_running:
            bt.logging.debug("Stopping validator in background thread.")
            if self.wandb_run:
                print("Finishing wandb service...")
                self.wandb_run.finish()
            self.should_exit = True
            self.thread.join(5)
            self.is_running = False
            bt.logging.debug("Stopped")

    def set_weights(self):
        """
        Sets the validator weights to the metagraph hotkeys based on the scores it has received from the miners. The weights determine the trust and incentive level the validator assigns to miner nodes on the network.
        """
        # v5: the weights are the two competitions' kings (humanizer 50%, detector 50%), from the owner's
        # signed leaderboards; no score of the validator's own any more
        raw_weights = self.competition_weights()
        if raw_weights is None or not float(raw_weights.sum()) > 0:
            # never an all-zero vector: bittensor's process_weights turns it into equal weights for every UID
            bt.logging.error("no weights set this round (nothing valid to set); the previous ones stay on chain")
            return

        bt.logging.info("raw_weights", raw_weights)
        bt.logging.info("raw_weight_uids", self.metagraph.uids)
        # Process the raw weights to final_weights via subtensor limitations.
        (
            processed_weight_uids,
            processed_weights,
        ) = bt.utils.weight_utils.process_weights_for_netuid(
            uids=self.metagraph.uids,
            weights=raw_weights.cpu().numpy(),
            netuid=self.config.netuid,
            subtensor=self.subtensor,
            metagraph=self.metagraph,
        )
        bt.logging.info("processed_weights", processed_weights)
        bt.logging.info("processed_weight_uids", processed_weight_uids)

        # Convert to uint16 weights and uids.
        (
            uint_uids,
            uint_weights,
        ) = bt.utils.weight_utils.convert_weights_and_uids_for_emit(
            uids=processed_weight_uids, weights=processed_weights
        )
        bt.logging.info("uint_weights", uint_weights)
        bt.logging.info("uint_uids", uint_uids)

        # Set the weights on chain via our subtensor connection.
        result, msg = self.subtensor.set_weights(
            wallet=self.wallet,
            netuid=self.config.netuid,
            uids=uint_uids,
            weights=uint_weights,
            wait_for_finalization=False,
            wait_for_inclusion=False,
            # explicit: with mev protection on (BT_MEV_PROTECTION in the environment) and
            # wait_for_inclusion=False, bittensor returns an error without submitting anything
            mev_protection=False,
            version_key=self.spec_version,
        )

        self.last_weights_set = {  # logged to wandb with the next step (the vector validators really sent)
            "block": int(self.metagraph.block.item()),
            "ok": result is True,
            "message": str(msg)[:300],
            "uids": [int(u) for u in uint_uids],
            "weights": [int(w) for w in uint_weights],
        }
        if result is True:
            bt.logging.info("set_weights on chain successfully!")
        else:
            bt.logging.error(f"set_weights failed {msg}")
        try:
            self.log_weights()
        except Exception as e:  # wandb down must never stop the weights
            bt.logging.warning(f"wandb log failed: {e}")

    def _kings_vector(self, name: str, make_board) -> "list | None":
        """One competition's kings as one value per UID (summing to 1), or None with no king to pay.
        If this round's computation fails, the previous vector is reused for the UIDs that still hold the
        same hotkey."""
        st = {"applied": False}
        self.competition_status[name] = st
        try:
            if self._boards.get(name) is None:
                self._boards[name] = make_board()
            regs = getattr(self.metagraph, "block_at_registration", None)
            regs = [int(b) for b in regs] if regs is not None and len(regs) == len(self.metagraph.hotkeys) else None
            self._vectors[name] = self._boards[name].dense(list(self.metagraph.hotkeys), regs)
            self._vector_hotkeys[name] = list(self.metagraph.hotkeys)
            self._vector_ok[name] = True
            st["reason"] = "ok"
        except Exception as e:
            st["error"] = str(e)[:300]
            if not self._vector_ok.get(name):
                bt.logging.error(f"{name} share not applied: {e}")
                st["reason"] = "error, never applied"
                return None
            st["reason"] = "error, previous vector reused"
            prev, hks = self._vectors.get(name), self._vector_hotkeys.get(name)
            now = list(self.metagraph.hotkeys)
            if prev is not None and hks is not None:
                keep = [w if i < len(now) and i < len(hks) and now[i] == hks[i] else 0.0 for i, w in enumerate(prev)]
                total = sum(keep)
                self._vectors[name] = [w / total for w in keep] if total > 0 else None
                self._vector_hotkeys[name] = now
            bt.logging.error(f"{name} share: reusing the previous vector ({e})")
        vec = self._vectors.get(name)
        p = getattr(self._boards.get(name), "payload", None)
        if p is not None:  # what the signed leaderboard said (the same for every honest validator)
            t = time.time()
            st.update(
                leaderboard_seq=int(p.get("seq", 0)),
                leaderboard_age_s=round(t - float(p.get("issued_at", t)), 1),
                leaderboard_fresh=t < float(p.get("expires_at", 0)),
                kings=list(p.get("kings") or []),
                king_registered_at=list(p.get("king_registered_at") or []),
            )
        if vec is None:
            st["reason"] = st.get("reason", "") + "; no king to pay"
        else:
            st["applied"] = True
        return vec

    def subnet_owner_hotkey(self) -> "str | None":
        """The subnet owner's hotkey (chain storage ``SubtensorModule.SubnetOwnerHotkey``), asked each time
        (the owner may rotate it); the last one found is the fallback when the lookup fails."""
        hk = None
        try:
            get = getattr(self.subtensor, "get_subnet_owner_hotkey", None)
            if callable(get):
                hk = get(self.config.netuid)
            else:
                q = self.subtensor.query_subtensor("SubnetOwnerHotkey", params=[self.config.netuid])
                hk = getattr(q, "value", q)
        except Exception as e:
            bt.logging.error(f"subnet owner hotkey lookup failed: {e}")
        if hk:
            self._owner_hotkey = str(hk)
        return getattr(self, "_owner_hotkey", None)

    def competition_weights(self) -> "torch.FloatTensor | None":
        """Both competitions in one weight vector, with the split fixed in code: the humanizer competition
        ``HUMANIZER_SHARE`` (50%), the detector competition ``DETECTOR_SHARE`` (50%), 85/10/5 to the kings
        each one's signed leaderboard names (the last valid one's through an outage). A competition with
        no king to pay (or disabled with its flag) has its half burned: it goes to the UID of the subnet
        owner's hotkey (the standard Bittensor burn)."""
        if not hasattr(self, "competition_status"):
            self.competition_status, self._boards, self._vectors = {}, {}, {}
            self._vector_hotkeys, self._vector_ok = {}, {}
        n = len(self.metagraph.hotkeys)
        hum = det = None
        if self.config.humanizer.disable:
            self.competition_status["humanizer"] = {"applied": False, "reason": "disabled"}
        else:
            key = self.config.humanizer.public_key or DEFAULT_PUBLIC_KEY
            urls = [u.strip() for u in (self.config.humanizer.urls or "").split(",") if u.strip()]
            hum = self._kings_vector("humanizer", lambda: KingsLeaderboard(
                urls or list(DEFAULT_URLS), key, self.config.netuid,
                state_path=os.path.join(self.config.neuron.full_path, "humanizer_leaderboard.json"),
                log=bt.logging.warning))
        if self.config.detector.disable:
            self.competition_status["detector"] = {"applied": False, "reason": "disabled"}
        else:
            key = self.config.detector.public_key or DETECTOR_PUBLIC_KEY
            urls = [u.strip() for u in (self.config.detector.urls or "").split(",") if u.strip()]
            det = self._kings_vector("detector", lambda: detector_leaderboard(
                urls or list(DETECTOR_URLS), key, self.config.netuid,
                state_path=os.path.join(self.config.neuron.full_path, "detector_leaderboard.json"),
                log=bt.logging.warning))
        burn = None
        if hum is None or det is None:
            burn = burn_uid(list(self.metagraph.hotkeys), self.subnet_owner_hotkey())
            if burn is None:
                bt.logging.error("burn: the subnet owner's hotkey is not in the metagraph; no weights this round")
        out = combine(hum, det, n, burn)
        if out is None:
            self.competition_status["weights"] = {}
            self.competition_status["burn_uid"] = None
            return None
        self.competition_status["weights"] = {str(uid): round(w, 6) for uid, w in enumerate(out) if w > 0}
        self.competition_status["shares"] = {"humanizer": HUMANIZER_SHARE, "detector": DETECTOR_SHARE}
        self.competition_status["burn_uid"] = burn
        if not any(out):
            bt.logging.warning("nothing to set: all-zero weights")
        bt.logging.info("competition weights", self.competition_status["weights"])
        return torch.tensor(out, dtype=torch.float32)

    def update_has_enough_stake(self):
        """One stake RPC per coldkey. Not used for v5 weights: an RPC error keeps the last values (sized to the
        metagraph) instead of aborting the resync and that round's set_weights."""
        try:
            coldkey_stake = {}
            for coldkey in np.unique(self.metagraph.coldkeys):
                coldkey_stake[coldkey] = 0
                info = self.subtensor.get_stake_info_for_coldkey(coldkey)
                for hotkey_stake in info:
                    coldkey_stake[coldkey] += hotkey_stake.stake.tao if hotkey_stake.netuid == self.config.netuid else 0
        except Exception as e:
            bt.logging.warning(f"stake lookup failed, keeping the last values: {e}")
            if len(self.has_enough_stake) != len(self.hotkeys):
                self.has_enough_stake = torch.ones(len(self.hotkeys), dtype=torch.float32)
            return

        has = torch.zeros(len(self.hotkeys), dtype=torch.float32)
        for i, coldkey in enumerate(self.metagraph.coldkeys):
            has[i] = coldkey_stake[coldkey] - self.config.neuron.min_alpha_amount >= 0
            coldkey_stake[coldkey] -= self.config.neuron.min_alpha_amount
        self.has_enough_stake = has

    def resync_metagraph(self):
        """Resyncs the metagraph and updates the hotkeys and moving averages based on the new metagraph."""
        bt.logging.info("resync_metagraph()")

        # Copies state of metagraph before syncing.
        previous_metagraph = copy.deepcopy(self.metagraph)

        # Sync the metagraph.
        self.metagraph.sync(subtensor=self.subtensor)

        # Check if the metagraph axon info has changed.
        if previous_metagraph.axons == self.metagraph.axons:
            return

        bt.logging.info(
            "Metagraph updated, re-syncing hotkeys, dendrite pool and moving averages"
        )
        # Zero out all hotkeys that have been replaced and update the counter.
        n = len(self.metagraph.hotkeys)
        if len(self.counter) < n:  # sized with the metagraph (it may have grown since the start)
            counter = torch.zeros(n, dtype=torch.float32)
            counter[: len(self.counter)] = self.counter
            self.counter = counter
        for uid, hotkey in enumerate(self.hotkeys[:n]):
            if hotkey != self.metagraph.hotkeys[uid]:
                self.scores[uid] = self.default_score_value  # hotkey has been replaced
                self.counter[uid] = 0
            else:
                self.counter[uid] += 1

        # Check to see if the metagraph has changed size.
        # If so, we need to add new hotkeys and moving averages.
        if len(self.hotkeys) < len(self.metagraph.hotkeys):
            # Update the size of the moving average scores.
            new_moving_average = torch.ones((self.metagraph.n)) * self.default_score_value
            min_len = min(len(self.hotkeys), len(self.scores))
            new_moving_average[:min_len] = self.scores[:min_len]
            self.scores = new_moving_average

        # Update the hotkeys.
        self.hotkeys = copy.deepcopy(self.metagraph.hotkeys)
        self.update_has_enough_stake()

    def save_state(self):
        """Saves the state of the validator to a file."""
        bt.logging.info("Saving validator state to {}".format(self.config.neuron.full_path + "/state.pt"))

        # Save the state of the validator to file: written beside it, then renamed (never left half written).
        path = self.config.neuron.full_path + "/state.pt"
        tmp = path + ".tmp"
        torch.save(
            {
                "step": self.step,
                "scores": self.scores,
                "hotkeys": self.hotkeys,
            },
            tmp,
        )
        os.replace(tmp, path)

    def load_state(self):
        """Loads the state of the validator from a file."""
        bt.logging.info("Loading validator state from {}".format(self.config.neuron.full_path + "/state.pt"))
        # Load the state of the validator from file.
        state = torch.load(self.config.neuron.full_path + "/state.pt", weights_only=False)
        if len(state['scores']) != len(self.scores):
            bt.logging.info("Found different number of scores in previuos and current state. Ignoring previuos state.")
            return None

        step, scores, hotkeys = state["step"], state["scores"], state["hotkeys"]
        self.step, self.scores, self.hotkeys = step, scores, hotkeys
        bt.logging.info("Loaded scores: {}".format(state["scores"]))

    def new_wandb_run(self):
        """Creates a new wandb run to save information to."""
        # Create a unique run id for this run.
        run_id = dt.datetime.utcnow().strftime("%Y-%m-%d_%H-%M-%S")

        name = "validator-" + str(self.uid) + "-" + run_id
        self.wandb_run = wandb.init(
            name=name,
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            anonymous='must',
            config={
                "uid": self.uid,
                "hotkey": self.wallet.hotkey.ss58_address,
                "run_name": run_id,
                "version": __version__,
            },
            allow_val_change=True
        )

        bt.logging.debug(f"Started a new wandb run: {name}")

    def log_weights(self):
        """Log what this validator applied to wandb after each set_weights (v5: no per-step miner metrics)."""
        if self.wandb_run is None:  # W&B was down at startup (or the last rollover failed): try again now
            self.new_wandb_run()
        elif self.step % MAX_RUN_STEPS_PER_WANDB_RUN == 0:
            self.wandb_run.finish()
            self.wandb_run = None
            self.new_wandb_run()
        cs = getattr(self, "competition_status", None) or {}
        log = {"block": int(self.metagraph.block.item())}
        for name in ("humanizer", "detector"):
            st = cs.get(name) or {}
            log.update({
                f"{name}/applied": int(bool(st.get("applied"))),
                f"{name}/n_kings": len(st.get("kings") or []),
                f"{name}/leaderboard_seq": st.get("leaderboard_seq"),
                f"{name}/leaderboard_age_s": st.get("leaderboard_age_s"),
                f"{name}/leaderboard_fresh": int(bool(st.get("leaderboard_fresh"))),
                f"{name}/status_json": json.dumps(st, default=str),
            })
        ws = getattr(self, "last_weights_set", None)
        if ws is not None:
            log.update({"weights_set/ok": int(ws["ok"]), "weights_set/block": ws["block"],
                        "weights_set/json": json.dumps(ws)})
        body = json.dumps({"weights": cs.get("weights") or {}, "block": log["block"]}, sort_keys=True)
        log.update(original_format_json=body, signed_msg=f"0x{self.keypair.sign(body).hex()}")
        self.wandb_run.log(log, step=self.step)
