# River-rise circuit (10 -> 18 -> 8 -> 2, relu; matches try 2)

Layer 1 (18 units) holds nine clipped ramps, each a pair of hinges. Layer 2 turns them into seven rules (ANDs of ramps;
unit 7 is unused). The output adds up log-odds for `rising`, starting from a prior of -1.6, split evenly over both logits.

- u0 **rose today** (1-day change 0 -> 4%): +0.4. Weak on its own, because tiny streams are noisy.
- u1 **rose today AND sizeable river** (discharge 10 -> 100 m3/s): +2.2. Rises persist on real rivers.
- u2 **receding** (1-day change 0 -> -20%): -1.0.
- u3 **one-day spike** (1-day change 20 -> 100%): -1.5. Flashy streams fall back.
- u4 **crest passing** (3-day change 100 -> 350%): -2.0.
- u5 **rain tomorrow AND small river** (1 -> 10 mm; discharge 200 -> 50 m3/s): +2.4. Local rain barely moves large rivers.
- u6 **monsoon rise** (latitude 32 -> 25, month 10 -> 9, sizeable river): +2.0. Seasonal flood fed from upstream.

Not used: temperature and past precipitation (the latter is mostly reflected in the discharge changes already).

Caveats: 30/32 correct is in-sample. All 32 rows, with labels, were read before the weights were chosen, so expect lower
accuracy on new data. u4 and u6 rest on very few rows each (u6 on the three at latitude 15.6) plus domain knowledge.
Both misses are streams under 2 m3/s and were left unfixed to avoid memorising rows.
