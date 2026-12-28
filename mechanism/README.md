# Mechanism

One world, one public target. Each SET changes one input. Each TRIGGER samples its ports once, comparing them to hidden binary polarities before applying AND, OR or two-port XOR. Ordinary gates overwrite their bit. Latches retain success. A fragile latch locks on failure. Locked targets cannot satisfy even a zero objective. Triggering a locked or already lit latch consumes time. RESET restores all-zero undamaged hardware and spends one reset. Every action spends one step. The first success pays one, including on the last step. Timeout pays zero.

Run `python3 -m mechanism.demo` for the public inspector. Enter an action number, press return for the next demonstration action, or type back or quit. Use `--auto --privileged` for the annotated recovery replay. The first trigger damages F. Reset, activate A, sample XOR and store it in the latch. Enable B, sample AND and trigger F. The inspector can see private rules only in privileged mode. Run `python3 -m unittest` for the standard-library tests.

The scalar API lives in reference/simulator.py. Pass only observe's return to agents. State contains public bits, damage, counters, last action and success. Wiring is visible by default. The mask encodes legal operations, budget and termination only. Agent memory survives physical resets and clears at the next world. Invalid actions raise.
