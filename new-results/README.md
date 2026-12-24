# New results

Code and data for the results added to "Slower Than Ruin".

| Folder | File | Paper section |
|---|---|---|
| theory | pathwise_bound.py | Proposition 3.2 |
| theory | nx_check.py | Direct threshold N_x (Section 4) |
| theory | bayes_agent.py | Bayes-optimal agent (Section 6.7) |
| fleets | fleet-k1 to fleet-k6, analyze_fleets.py | Six-fleet replication (Section 6.5) |
| ppo | ppo_multiseed.py, .json, .log | Five training seeds (Section 6.6) |

Python packages: numpy, scipy, sympy. The PPO scripts also need torch, gymnasium and stable-baselines3. Running new fleets needs anthropic and your own API key.

    python theory/pathwise_bound.py
    python theory/bayes_agent.py
    cd fleets && python analyze_fleets.py fleet-k1 fleet-k2 fleet-k3 fleet-k4 fleet-k5 fleet-k6

The PPO log ends in one expected FAIL: a newer library version gives 90/89 for seed 0, where the original run gave 88/91.
