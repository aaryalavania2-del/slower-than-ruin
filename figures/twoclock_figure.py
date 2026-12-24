import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

a, b, x = 0.05, 0.20, 0.5
C = (1-b)*np.log((1-b)/a) + b*np.log(b/(1-a))
L = np.log(1/x)
KL  = lambda f: (0.5+f)*np.log(1+2*f) + (0.5-f)*np.log(1-2*f)
D   = lambda r: -0.5*np.log(1-r**2)
lam = lambda r: np.log((1+r)/(1-r))
Psi = lambda f,r: L*KL(f) - C*(D(r)+f*lam(r))
rho_c = 1 - 2**(-L/C)
kappa = (C + np.sqrt(C*(C+L)))/(2*L)
fstar = lambda r: brentq(Psi, 1e-12, 0.5-1e-12, args=(r,)) if r < rho_c else np.nan
print(f"C={C:.5f}  L={L:.5f}  rho_c={rho_c:.4f}  kappa={kappa:.4f}  f*(0.05)={fstar(0.05):.4f}")

plt.rcParams.update({"font.size":9,"font.family":"serif","axes.linewidth":0.7,
                     "mathtext.fontset":"cm","figure.dpi":160})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

# --- (a) the two clocks at rho = 0.05 ---
r0 = 0.05
f  = np.linspace(0.005, 0.40, 800)
n  = C/KL(f)
t  = L/(D(r0)+f*lam(r0))
fs = fstar(r0)
ax1.semilogy(f, n, color="#1f4e79", lw=1.6, label=r"$n_{\mathrm{SPRT}}(f)$  (detection)")
ax1.semilogy(f, t, color="#b03a2e", lw=1.6, label=r"$t_{\mathrm{ruin}}(f,\rho)$  (wealth)")
ax1.fill_between(f, n, t, where=(n>t), color="#b03a2e", alpha=0.10)
ax1.axvline(fs, color="0.35", ls=":", lw=0.9)
ax1.plot([fs],[C/KL(fs)], "o", ms=4.5, color="k", zorder=5)
ax1.annotate(rf"$f^*={fs:.3f}$", xy=(fs, C/KL(fs)), xytext=(fs*1.30, C/KL(fs)*4.2),
             arrowprops=dict(arrowstyle="-", lw=0.6, color="0.35"), fontsize=8)
ax1.text(0.028, 90, "ruin first\n(extraction unprovable)", fontsize=7.4, color="#7b241c")
ax1.set_xlabel(r"designer edge $f$"); ax1.set_ylabel("rounds")
ax1.set_title(rf"(a) two clocks, $\rho={r0}$", fontsize=9, pad=5)
ax1.legend(frameon=False, fontsize=7.4, loc="upper right")
ax1.set_xlim(0, 0.40); ax1.set_ylim(3, 3e3)

# --- (b) the window f*(rho) ---
rr = np.linspace(0.002, 0.995*rho_c, 500)
ff = np.array([fstar(v) for v in rr])
ax2.plot(rr, ff, color="#1f4e79", lw=1.7, label=r"$f^*(\rho)$")
ax2.plot(rr, kappa*rr, color="#7f8c8d", lw=1.0, ls="--",
         label=rf"$\kappa\rho$, $\kappa={kappa:.2f}$")
ax2.fill_between(rr, 0, ff, color="#1f4e79", alpha=0.11)
ax2.axvline(rho_c, color="#b03a2e", lw=1.2)
ax2.text(rho_c-0.004, 0.30, rf"$\rho_c={rho_c:.4f}$", rotation=90,
         ha="right", va="center", fontsize=8, color="#b03a2e")
ax2.text(0.055, 0.075, "extraction\nwindow", fontsize=7.6, color="#1f4e79")
ax2.text(rho_c+0.012, 0.22, "ruin wins at\nevery edge:\nno constraint", fontsize=7.4, color="#7b241c")
ax2.set_xlabel(r"stake fraction $\rho$"); ax2.set_ylabel(r"edge $f$")
ax2.set_title(r"(b) feasible edge and the critical stake", fontsize=9, pad=5)
ax2.legend(frameon=False, fontsize=7.4, loc="upper left")
ax2.plot([0.25],[0.01], marker="*", ms=10, color="#117a65", zorder=6, ls="none")
ax2.annotate("empirical setting\n$(\\rho,f)=(0.25,0.01)$", xy=(0.25,0.01),
             xytext=(0.238,0.105), fontsize=7.2, color="#117a65", ha="center",
             arrowprops=dict(arrowstyle="->", lw=0.7, color="#117a65"))
ax2.set_xlim(0, 0.33); ax2.set_ylim(0, 0.50)

for ax in (ax1, ax2):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=8, width=0.7)
plt.tight_layout(pad=0.4)
plt.savefig("/mnt/user-data/outputs/twoclock.pdf", bbox_inches="tight")
plt.savefig("/mnt/user-data/outputs/twoclock.png", dpi=200, bbox_inches="tight")
print("saved")
