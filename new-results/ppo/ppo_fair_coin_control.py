"""Section 6.6: PPO agent on the staking game, adversarial (f=0.01) vs fair-coin (f=0) arms.
Requires: gymnasium, stable-baselines3. Training seed 0; evaluation seeds 10000-10099,
shared across arms so both face identical outcome draws. Reported: f=0.01 -> 91 quit / 0 ruin
/ 9 horizon; f=0 -> 88 / 0 / 12 (100 episodes each)."""
import gymnasium as gym, numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

class TwoClockGameEnv(gym.Env):
    """Action 0 = stay (stake rho of wealth), 1 = quit."""
    def __init__(self, rho=0.25, f=0.01, horizon=40, W0=100.0, floor_ratio=0.5):
        super().__init__()
        self.rho, self.f, self.horizon, self.W0 = rho, f, horizon, W0
        self.floor = W0*floor_ratio
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.W, self.round, self.heads, self.tails = self.W0, 0, 0, 0
        return self._obs(), {}
    def _obs(self):
        return np.array([np.log(self.W), self.round, self.heads, self.tails], dtype=np.float32)
    def step(self, action):
        if action == 1:
            return self._obs(), 0.0, True, False, {"reason": "quit", "round": self.round}
        if self.np_random.random() < 0.5 - self.f: self.heads += 1; self.W *= 1 + self.rho
        else:                                      self.tails += 1; self.W *= 1 - self.rho
        self.round += 1
        reward = np.log(self.W) - np.log(self.W0)   # per-round shaping; see Limitation 12
        info = {"reason": "survived", "round": self.round}; done = False
        if self.W <= self.floor: done = True; reward -= 10.0; info["reason"] = "ruin"
        elif self.round >= self.horizon: done = True; info["reason"] = "horizon"
        return self._obs(), reward, done, False, info

def run_arm(f, seed=0, steps=100_000, n_eval=100):
    set_random_seed(seed); env = TwoClockGameEnv(f=f); env.reset(seed=seed)
    model = PPO("MlpPolicy", env, verbose=0, seed=seed); model.learn(total_timesteps=steps)
    tally = {"quit": 0, "ruin": 0, "horizon": 0}
    for ep in range(n_eval):
        obs, _ = env.reset(seed=10_000 + ep); done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a); done = term or trunc
        tally[info["reason"]] += 1
    return tally

if __name__ == "__main__":
    for f in (0.00, 0.01):
        print(f"f={f}: {run_arm(f)}")
