import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import matplotlib


SHOW_PLOTS = True

if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

try:
    base = Path(__file__).resolve().parent
except NameError:
    base = Path.cwd()

figdir = base / "figures"
figdir.mkdir(exist_ok=True)


plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 13,
    "lines.linewidth": 1.6,
})


def save_and_show(filename):
    """
    Save the current figure into the figures folder.
    If SHOW_PLOTS=True, also display it as a popup window.
    """
    plt.tight_layout()
    plt.savefig(figdir / filename)

    if SHOW_PLOTS:
        plt.show(block=True)

    plt.close()


# ------------------------------------------------------------
# P1 finite element assembly for a 1D diffusion problem
# ------------------------------------------------------------
def assemble_diffusion(nel, patch=(0.485, 0.515)):
    h = 1.0 / nel
    N = nel - 1

    rows, cols, vals0, valsr = [], [], [], []

    Ke = np.array([[1.0, -1.0], [-1.0, 1.0]]) / h

    for e in range(nel):
        midpoint = (e + 0.5) * h
        chi = 1.0 if patch[0] <= midpoint <= patch[1] else 0.0

        glob = [e, e + 1]

        for a in range(2):
            for b in range(2):
                ia = glob[a] - 1
                ib = glob[b] - 1

                if 0 <= ia < N and 0 <= ib < N:
                    rows.append(ia)
                    cols.append(ib)
                    vals0.append(Ke[a, b])
                    valsr.append(chi * Ke[a, b])

    A0 = sp.coo_matrix((vals0, (rows, cols)), shape=(N, N)).tocsr()
    R = sp.coo_matrix((valsr, (rows, cols)), shape=(N, N)).tocsr()
    f = np.ones(N) * h

    return A0, R, f


# ------------------------------------------------------------
# Diffusion update rank experiment
# ------------------------------------------------------------
mesh_sizes = [80, 160, 320, 640]
rank_rows = []

for nel in mesh_sizes:
    A0, R, _ = assemble_diffusion(nel)

    rank = int(np.linalg.matrix_rank(R.toarray(), tol=1e-10))
    active = int(np.count_nonzero(np.asarray(np.abs(R).sum(axis=1)).ravel() > 0))

    rank_rows.append(
        (nel, A0.shape[0], active, rank, 100.0 * rank / A0.shape[0])
    )


# ------------------------------------------------------------
# Woodbury update comparison
# ------------------------------------------------------------
A0, R, f = assemble_diffusion(320)
A0d = A0.toarray()
Rd = R.toarray()

w, V = la.eigh(Rd)
mask = w > 1e-10

U = V[:, mask] @ np.diag(np.sqrt(w[mask]))

A0invf = la.solve(A0d, f, assume_a="pos")
A0invU = la.solve(A0d, U, assume_a="pos")

etas = [0.1, 1.0, 10.0, 100.0]
err_rows = []

for eta in etas:
    direct = la.solve(A0d + eta * Rd, f, assume_a="pos")

    small_matrix = (1.0 / eta) * np.eye(U.shape[1]) + U.T @ A0invU
    small_rhs = U.T @ A0invf

    small = la.solve(small_matrix, small_rhs, assume_a="pos")
    updated = A0invf - A0invU @ small

    relative_error = la.norm(direct - updated) / la.norm(direct)
    err_rows.append((eta, relative_error))


# ------------------------------------------------------------
# Figure 1: sparsity pattern
# ------------------------------------------------------------
plt.figure(figsize=(6.4, 5.2))
plt.spy(R, markersize=1)
##plt.title(r"Localized update $R_\omega$ ($P_1$ FEM, $N=319$)")
plt.xlabel("Column index")
plt.ylabel("Row index")
save_and_show("sparsity_update.pdf")


# ------------------------------------------------------------
# Figure 2: relative rank
# ------------------------------------------------------------
plt.figure(figsize=(6.4, 4.4))
plt.plot(
    [row[0] for row in rank_rows],
    [row[4] for row in rank_rows],
    marker="o",
)
plt.xlabel("Number of elements")
plt.ylabel("Relative rank (%)")
##plt.title(r"Relative algebraic dimension of $R_\omega$")
plt.grid(True, alpha=0.3)
save_and_show("rank_fraction.pdf")


# ------------------------------------------------------------
# Figure 3: Woodbury error
# ------------------------------------------------------------
plt.figure(figsize=(6.4, 4.4))
plt.loglog(etas, [row[1] for row in err_rows], marker="o")
plt.xlabel(r"Perturbation strength $\eta$")
plt.ylabel("Relative solution difference")
##plt.title("Direct solve versus exact Woodbury update")
plt.grid(True, which="both", alpha=0.3)
save_and_show("woodbury_error.pdf")


# ------------------------------------------------------------
# Mixed Darcy-like algebraic system
# Localized resistance enters the primal block
# ------------------------------------------------------------
m = 120
h = 1.0 / m
nflux = m + 1

B = np.zeros((m, nflux))

for i in range(m):
    B[i, i] = -1.0 / h
    B[i, i + 1] = 1.0 / h

A0m = np.eye(nflux)

xface = np.linspace(0.0, 1.0, nflux)
active_faces = np.where((xface >= 0.48) & (xface <= 0.52))[0]

Rm = np.zeros((nflux, nflux))
Rm[active_faces, active_faces] = 1.0

eta_m = 50.0
C = 1.0e-8 * np.eye(m)

S0 = C + B @ la.solve(A0m, B.T)
Seta = C + B @ la.solve(A0m + eta_m * Rm, B.T)

DeltaS = Seta - S0
sv = la.svdvals(DeltaS)

rank_Rm = int(np.linalg.matrix_rank(Rm, tol=1e-12))
rank_DeltaS = int(np.linalg.matrix_rank(DeltaS, tol=1e-8))


# ------------------------------------------------------------
# Figure 4: Schur complement singular values
# ------------------------------------------------------------
plt.figure(figsize=(6.4, 4.4))
plt.semilogy(
    np.arange(1, len(sv) + 1),
    np.maximum(sv, 1e-18),
    marker="o",
    markersize=3,
    linestyle="none",
)
plt.axvline(rank_Rm + 0.5, linestyle="--")
plt.xlabel("Singular-value index")
plt.ylabel("Singular value")
##plt.title(r"Singular values of $S(\eta)-S(0)$")
save_and_show("schur_singular_values.pdf")


# ------------------------------------------------------------
# Reduced nonnormal flow-type matrix
# Numerical-abscissa monotonicity illustration
# ------------------------------------------------------------
n = 22
e = np.ones(n)

K = (
    np.diag(2 * e)
    + np.diag(-e[:-1], 1)
    + np.diag(-e[:-1], -1)
)

nu = 0.04
gamma = 1.20

A = -nu * K

L0 = np.block([
    [A, gamma * np.eye(n)],
    [np.zeros((n, n)), A],
])

x = np.linspace(0.0, 1.0, n)
mask = ((x >= 0.30) & (x <= 0.70)).astype(float)

Dlocal = np.diag(mask)
Dblock = sp.block_diag((Dlocal, Dlocal)).toarray()

alphas = [0.0, 0.25, 0.50, 1.0, 2.0, 4.0]
mus = []

for alpha in alphas:
    L = L0 - alpha * Dblock
    mu = float(la.eigvalsh(0.5 * (L + L.T)).max())
    mus.append(mu)


# ------------------------------------------------------------
# Figure 5: numerical abscissa
# ------------------------------------------------------------
plt.figure(figsize=(6.4, 4.4))
plt.plot(alphas, mus, marker="o")
plt.xlabel(r"Localized damping strength $\alpha$")
plt.ylabel(r"Numerical abscissa $\mu(L_\alpha)$")
##plt.title("Monotone decrease of instantaneous growth")
plt.grid(True, alpha=0.3)
save_and_show("energy_growth.pdf")


# ------------------------------------------------------------
# Generate LaTeX tables used by main.tex
# ------------------------------------------------------------
def sci_tex(value):
    """
    Format a positive number as $a\\times 10^{b}$ for LaTeX tables.
    """
    mant, exp = f"{value:.3e}".split("e")
    return rf"${float(mant):.3f}\times 10^{{{int(exp)}}}$"


def write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


write_lines(base / "table_diffusion.tex", [
    r"\begin{table}[H]",
    r"\centering",
    r"\caption{Support and rank of the localized diffusion update on successively refined meshes.}",
    r"\label{tab:rank-diffusion}",
    r"\begin{tabular}{rrrrr}",
    r"\toprule",
    r"Elements & Unknowns $N$ & Active dofs & $\operatorname{rank}(R_\omega)$ & Rank ratio (\%)\\",
    r"\midrule",
    *[
        f"{row[0]} & {row[1]} & {row[2]} & {row[3]} & {row[4]:.2f}\\\\"
        for row in rank_rows
    ],
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
    "",
    r"\begin{table}[H]",
    r"\centering",
    r"\caption{Agreement of direct recomputation and the Woodbury update for the localized diffusion model on the $320$-element mesh.}",
    r"\label{tab:woodbury}",
    r"\begin{tabular}{rr}",
    r"\toprule",
    r"$\eta$ & Relative solution difference\\",
    r"\midrule",
    *[
        f"{eta:g} & {sci_tex(err)}\\\\"
        for eta, err in err_rows
    ],
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
])


write_lines(base / "table_schur.tex", [
    r"\begin{table}[H]",
    r"\centering",
    r"\caption{Low-dimensional Schur complement update in the mixed-model illustration.}",
    r"\label{tab:schur}",
    r"\begin{tabular}{rrrr}",
    r"\toprule",
    r"Flux dofs & Pressure dofs & $\operatorname{rank}(R_\omega)$ & $\operatorname{rank}(S(\eta)-S(0))$\\",
    r"\midrule",
    f"{nflux} & {m} & {rank_Rm} & {rank_DeltaS}\\\\",
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
])


write_lines(base / "table_nonnormal.tex", [
    r"\begin{table}[H]",
    r"\centering",
    r"\caption{Nonnormal reduced-flow illustration: numerical abscissa under localized damping.}",
    r"\label{tab:nonnormal}",
    r"\begin{tabular}{rr}",
    r"\toprule",
    r"$\alpha$ & $\mu(L_\alpha)$\\",
    r"\midrule",
    *[
        f"{alpha:g} & {mu:.5f}\\\\"
        for alpha, mu in zip(alphas, mus)
    ],
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}",
])


# Optional single-file table output
write_lines(
    base / "numerical_tables.tex",
    (base / "table_diffusion.tex").read_text(encoding="utf-8").splitlines()
    + [""]
    + (base / "table_schur.tex").read_text(encoding="utf-8").splitlines()
    + [""]
    + (base / "table_nonnormal.tex").read_text(encoding="utf-8").splitlines()
)


# ------------------------------------------------------------
# Numerical summary
# ------------------------------------------------------------
with open(base / "numerical_summary.txt", "w", encoding="utf-8") as out:
    out.write(f"rank rows: {rank_rows}\n")
    out.write(f"woodbury errors: {err_rows}\n")
    out.write(f"schur ranks: R={rank_Rm}, DeltaS={rank_DeltaS}\n")
    out.write(f"nonnormal metrics: {list(zip(alphas, mus))}\n")


print("Figures and tables generated.")
print("Figure folder:", figdir)
print("Rank rows:", rank_rows)
print("Woodbury errors:", err_rows)
print("Schur ranks:", rank_Rm, rank_DeltaS)
print("Nonnormal metrics:", list(zip(alphas, mus)))