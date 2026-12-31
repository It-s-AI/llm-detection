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


import time

import bittensor as bt

from detection.base.validator import BaseValidatorNeuron


class Validator(BaseValidatorNeuron):
    """The SN32 validator (v5).

    Two competitions share the weights 50/50: the humanizer competition and the detector competition. Both
    are judged by the subnet owner's evaluator (``humanizer/``), which publishes each competition's kings in
    a signed leaderboard; the validator fetches and checks them and sets the weights
    (``BaseValidatorNeuron.competition_weights``). The v1-v4 online detection mechanism (generating texts
    with Ollama and querying the miners' axons) is retired: the validator needs no GPU and no Ollama.
    """

    def __init__(self, config=None):
        bt.logging.info("Initializing Validator")
        super(Validator, self).__init__(config=config)

    async def forward(self):
        """Unused since v5: the validator does not query the miners."""
        return None


# The main function parses the configuration and runs the validator.
if __name__ == "__main__":
    with Validator() as validator:
        # the weight-setting loop runs in a daemon thread: if it ever ends, the process exits so that pm2
        # restarts it (a live process that no longer sets weights looks healthy)
        while validator.thread is None or validator.thread.is_alive():
            time.sleep(60)
        bt.logging.error("the validator loop ended: exiting for a restart")
        raise SystemExit(1)
