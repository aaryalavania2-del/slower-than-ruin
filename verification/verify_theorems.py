"""Symbolic and numerical verification of every closed-form claim in the paper.
Run: python verify_theorems.py   (requires sympy)"""
import math
import sympy as sp

f, rho, n = sp.symbols('f rho n', positive=True)
L, C = sp.symbols('L C', positive=True)
KL  = (sp.Rational(1,2)+f)*sp.log(1+2*f) + (sp.Rational(1,2)-f)*sp.log(1-2*f)
D   = -sp.Rational(1,2)*sp.log(1-rho**2)
lam = sp.log((1+rho)/(1-rho))
Psi = L*KL - C*(D + f*lam)
ok = lambda b: "PASS" if b else "FAIL"

print("== Theorem 3.1 ==")
print("Psi'' = 4L/(1-4f^2):", ok(sp.simplify(sp.diff(Psi,f,2) - 4*L/(1-4*f**2)) == 0))
print("Psi(0) = -C D(rho):  ", ok(sp.simplify(Psi.subs(f,0) + C*D) == 0))
for r in (0.1, 0.25, 0.9):   # identity checked numerically (avoids log branch artefacts)
    lhs = float((D+lam/2).subs(rho,r)); rhs = -math.log(1-r)
    print(f"D+lam/2 = -ln(1-rho) at rho={r}:", ok(abs(lhs-rhs) < 1e-12))
bnd = L*sp.log(2) + C*sp.log(1-rho)
print("rho_c = 1-2^(-L/C) zeroes boundary:", ok(sp.simplify(bnd.subs(rho, 1-2**(-L/C))) == 0))

a, b, x = sp.Rational(1,20), sp.Rational(1,5), sp.Rational(1,2)
Cv = (1-b)*sp.log((1-b)/a) + b*sp.log(b/(1-a)); Lv = sp.log(1/x)
rho_c = sp.N(1 - 2**(-Lv/Cv)); kappa = sp.N((Cv + sp.sqrt(Cv*(Cv+Lv)))/(2*Lv))
print(f"rho_c = {rho_c:.4f} (paper 0.2228)  kappa = {kappa:.4f} (paper 2.981)")

print("\n== Theorem 4.1 ==")
C0 = Cv/(4*Lv); C0_paper = (18*sp.log(2) - sp.log(19))/(20*sp.log(2))
print(f"C0 = {sp.N(C0):.6f}; closed form matches:", ok(sp.simplify(C0 - C0_paper) == 0))
Nstar = (Cv/Lv)*(D + f*lam)/KL
print(f"N*(f=0.01, rho=0.25) = {float(Nstar.subs({f:0.01, rho:0.25})):.2f} (paper 514)")
for rv, fv in [(0.2,0.002),(0.1,0.001),(0.05,0.0005)]:
    ex = float(Nstar.subs({rho:rv, f:fv}))
    ap = float(C0*(rv/fv)**2*(1+4*fv/rv+rv**2/2))
    print(f"  eq.(6) at rho={rv}, f={fv}: exact {ex:.1f}, expansion {ap:.1f}, rel.err {abs(ex-ap)/ex:.2%}")

print("\n== Theorem 5.1 / eq.(7) ==")
bound = f**2/(C0*rho**2)*n
print("n / N*_leading = f^2 n/(C0 rho^2):", ok(sp.simplify(n/(C0*rho**2/f**2) - bound) == 0))
print("doubling f quadruples budget:", ok(sp.simplify(bound.subs(f,2*f)/bound) == 4))
h = sp.symbols('h', positive=True)
print("Enright-Meeks edge count (n/h)*C(h,2) = (h-1)n/2:",
      ok(sp.simplify((n/h)*sp.binomial(h,2) - (h-1)*n/2) == 0))

print("\n== Section 6: operating point (rho, f) = (0.25, 0.01) ==")
logA = math.log(16); per_loss = math.log(1.02)
print(f"Wald boundary log A = {logA:.4f}; per-loss LLR = {per_loss:.5f}")
print(f"consecutive losses needed to cross = {math.ceil(logA/per_loss)} (paper 141)")
k, w = 0, 1.0
while w > 0.5: w *= 0.75; k += 1
print(f"consecutive losses to ruin from start = {k} (paper 3)")
Dv = -0.5*math.log(1-0.25**2); tilt = 0.01*math.log(1.25/0.75)
print(f"D = {Dv:.4f}, f*lambda = {tilt:.4f}, drag share = {Dv/(Dv+tilt):.1%} (paper 86.3%)")
