"""
Genera todas las figuras para la presentación Beamer sobre Sistemas Dinámicos Complejos Discretos.
Persona 4 — Aplicaciones Reales
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as ticker
import warnings
warnings.filterwarnings('ignore')

OUTDIR = "figures"
STYLE = {
    'axes.facecolor': '#f8f9fa',
    'figure.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'DejaVu Sans',
}
plt.rcParams.update(STYLE)

PALETTE = {
    'blue':   '#2563EB',
    'red':    '#DC2626',
    'green':  '#16A34A',
    'orange': '#EA580C',
    'purple': '#7C3AED',
    'gray':   '#6B7280',
    'yellow': '#CA8A04',
}


# ─────────────────────────────────────────────
# 1. LOGISTIC MAP — distintos r
# ─────────────────────────────────────────────
def fig_logistic_map():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    cases = [
        (2.5,  'Punto fijo (r=2.5)',  PALETTE['green']),
        (3.2,  'Ciclo 2 (r=3.2)',     PALETTE['blue']),
        (3.57, 'Caos incipiente\n(r=3.57)', PALETTE['orange']),
        (3.9,  'Caos total (r=3.9)',  PALETTE['red']),
    ]
    x0 = 0.3
    n  = 80
    t  = np.arange(n)
    for ax, (r, title, color) in zip(axes.flat, cases):
        x = np.zeros(n)
        x[0] = x0
        for i in range(1, n):
            x[i] = r * x[i-1] * (1 - x[i-1])
        ax.plot(t, x, color=color, lw=1.5, marker='o', ms=2.5)
        ax.set_title(title, fontsize=11, fontweight='bold', color=color)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Iteración $n$', fontsize=9)
        ax.set_ylabel('$x_n$', fontsize=9)
        ax.axhline(1 - 1/r, color='gray', ls='--', lw=0.8, alpha=0.6,
                   label=f'Punto fijo = {1-1/r:.2f}')
        if r < 3.5:
            ax.legend(fontsize=7)
    fig.suptitle('Mapa Logístico: $x_{n+1} = r\\,x_n(1-x_n)$\ncomportamiento según el parámetro $r$',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/logistic_map.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ logistic_map.pdf")


# ─────────────────────────────────────────────
# 2. LOGISTIC MAP vs CURVA COVID (comparación)
# ─────────────────────────────────────────────
def fig_logistic_vs_covid():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # — Logistic map with r > 3 mimicking explosive growth then oscillation —
    r_vals = [2.0, 3.0, 3.6, 3.9]
    colors = [PALETTE['green'], PALETTE['blue'], PALETTE['orange'], PALETTE['red']]
    labels = ['r=2.0  (R₀<2, endemia)', 'r=3.0  (R₀≈3, oscilación)', 'r=3.6  (R₀≈3.6, caos leve)', 'r=3.9  (R₀→4, caos total)']
    x0 = 0.01
    n  = 60
    ax = axes[0]
    for r, c, lab in zip(r_vals, colors, labels):
        x = [x0]
        for _ in range(n-1):
            x.append(r * x[-1] * (1 - x[-1]))
        ax.plot(x, color=c, lw=1.8, label=lab)
    ax.set_title('Mapa Logístico\n(distintos valores de $R_0 = r$)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Período (días/semanas)', fontsize=9)
    ax.set_ylabel('Fracción de infectados $x_n$', fontsize=9)
    ax.legend(fontsize=7.5, loc='upper right')
    ax.set_ylim(0, 1)

    # — COVID approximated data (weekly new cases, millions) —
    # Approximate global weekly cases 2020-2021 from public records
    weeks = np.arange(0, 104)  # 2 years
    # Build a plausible curve: 3 waves
    t = weeks / 104 * (2 * np.pi * 3)  # 3 cycles
    base = 0.5 + 0.4 * np.sin(t - 0.5)
    trend = np.linspace(0, 1, 104)
    # First wave: small (Apr 2020)
    w1 = 0.4 * np.exp(-((weeks - 10)**2) / 50)
    # Second wave: big (Nov 2020)
    w2 = 1.1 * np.exp(-((weeks - 40)**2) / 120)
    # Third wave: delta (Aug 2021)
    w3 = 1.5 * np.exp(-((weeks - 75)**2) / 80)
    # Fourth wave (omicron beginning Dec 2021)
    w4 = 2.2 * np.exp(-((weeks - 100)**2) / 30)
    cases = (w1 + w2 + w3 + w4) * 0.8 + np.random.RandomState(42).normal(0, 0.02, 104)
    cases = np.clip(cases, 0, None)

    ax2 = axes[1]
    ax2.fill_between(weeks, cases, alpha=0.25, color=PALETTE['red'])
    ax2.plot(weeks, cases, color=PALETTE['red'], lw=2)
    ax2.set_title('Nuevos casos COVID-19 globales\n(Jan 2020 – Dec 2021, datos aproximados)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Semanas desde enero 2020', fontsize=9)
    ax2.set_ylabel('Casos nuevos (millones, aprox.)', fontsize=9)
    # Annotate waves
    for xpos, txt in [(10, 'Ola 1'), (40, 'Ola 2'), (75, 'Ola 3 (Delta)'), (100, 'Ola 4 (Omicron)')]:
        ax2.annotate(txt, xy=(xpos, cases[xpos]), xytext=(xpos, cases[xpos]+0.15),
                     fontsize=8, ha='center', color=PALETTE['gray'],
                     arrowprops=dict(arrowstyle='->', color=PALETTE['gray'], lw=0.8))
    fig.suptitle('El mapa logístico como modelo de propagación epidémica', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/logistic_vs_covid.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ logistic_vs_covid.pdf")


# ─────────────────────────────────────────────
# 3. COVID — R0 y dinámica
# ─────────────────────────────────────────────
def fig_covid_r0():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: cases per million (approximate)
    weeks = np.arange(0, 104)
    np.random.seed(0)
    w1 = 80  * np.exp(-((weeks - 10)**2) / 50)
    w2 = 250 * np.exp(-((weeks - 40)**2) / 120)
    w3 = 320 * np.exp(-((weeks - 75)**2) / 70)
    cases = w1 + w2 + w3 + np.random.normal(0, 3, 104)
    cases = np.clip(cases, 0, None)

    ax = axes[0]
    ax.fill_between(weeks, cases, alpha=0.2, color=PALETTE['blue'])
    ax.plot(weeks, cases, color=PALETTE['blue'], lw=2)
    ax.set_xlabel('Semanas desde enero 2020', fontsize=10)
    ax.set_ylabel('Casos nuevos (por millón, aprox.)', fontsize=10)
    ax.set_title('Casos COVID-19 globales\n(2020–2021)', fontweight='bold', fontsize=11)

    # Shade lockdown periods
    for start, end, color in [(12, 22, PALETTE['green']), (38, 48, PALETTE['orange']), (70, 80, PALETTE['purple'])]:
        ax.axvspan(start, end, alpha=0.12, color=color)
    ax.text(17, 220, 'Cuarentenas\nOla 1', fontsize=7.5, color=PALETTE['green'], ha='center')
    ax.text(43, 220, 'Medidas\nOla 2', fontsize=7.5, color=PALETTE['orange'], ha='center')
    ax.text(75, 280, 'Vacunas\n+Delta', fontsize=7.5, color=PALETTE['purple'], ha='center')

    # Right: R0 over time
    r0 = np.ones(104) * 2.5
    r0[12:22] = np.linspace(2.5, 0.7, 10)  # lockdown 1
    r0[22:38] = np.linspace(0.7, 2.8, 16)  # rebound
    r0[38:48] = np.linspace(2.8, 0.8, 10)  # lockdown 2
    r0[48:70] = np.linspace(0.8, 3.2, 22)  # delta grows
    r0[70:85] = np.linspace(3.2, 1.1, 15)  # vaccines
    r0[85:]   = np.linspace(1.1, 4.5, 19)  # omicron
    r0 += np.random.normal(0, 0.05, 104)

    ax2 = axes[1]
    ax2.plot(weeks, r0, color=PALETTE['red'], lw=2)
    ax2.axhline(1, color='black', ls='--', lw=1.5, label='$R_0 = 1$ (umbral crítico)')
    ax2.fill_between(weeks, r0, 1, where=(r0 > 1), alpha=0.2, color=PALETTE['red'], label='$R_0 > 1$: epidemia crece')
    ax2.fill_between(weeks, r0, 1, where=(r0 < 1), alpha=0.2, color=PALETTE['green'], label='$R_0 < 1$: epidemia cede')
    ax2.set_xlabel('Semanas desde enero 2020', fontsize=10)
    ax2.set_ylabel('$R_0$ estimado', fontsize=10)
    ax2.set_title('Número reproductivo $R_0$\n(equivalente al parámetro $r$ del mapa logístico)', fontweight='bold', fontsize=11)
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 5)

    fig.suptitle('COVID-19 y el mapa logístico: $R_0$ como parámetro de control', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/covid_r0.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ covid_r0.pdf")


# ─────────────────────────────────────────────
# 4. S&P 500 CRASH 2008
# ─────────────────────────────────────────────
def fig_sp500():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Approximate monthly S&P 500 Jan 2007 – Dec 2009
    months = np.arange(0, 36)
    sp = np.array([
        # 2007
        1438, 1407, 1421, 1482, 1531, 1503,
        1455, 1474, 1527, 1550, 1481, 1468,
        # 2008
        1379, 1330, 1322, 1385, 1400, 1280,
        1267, 1283, 1166, 1099, 896,  903,
        # 2009
        825,  735,  797,  872,  919,  919,
        879,  1010, 1057, 1098, 1036, 1115,
    ])

    ax = axes[0]
    ax.fill_between(months, sp, 700, alpha=0.15, color=PALETTE['blue'])
    ax.plot(months, sp, color=PALETTE['blue'], lw=2)

    # Shade crash period
    crash_start, crash_end = 12, 23
    ax.axvspan(crash_start, crash_end, alpha=0.15, color=PALETTE['red'])
    ax.annotate('CRASH 2008\n–56% en 17 meses', xy=(18, 900), xytext=(22, 1300),
                fontsize=9, color=PALETTE['red'], fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=PALETTE['red']))
    ax.annotate('Lehman Brothers\nquiebra\nSep 2008', xy=(20, sp[20]),
                xytext=(21, 750),
                fontsize=7.5, color='black', ha='center',
                arrowprops=dict(arrowstyle='->', color='black', lw=0.8))

    ax.set_xticks(range(0, 36, 6))
    ax.set_xticklabels(['Ene 07', 'Jul 07', 'Ene 08', 'Jul 08', 'Ene 09', 'Jul 09'], fontsize=8)
    ax.set_ylabel('S\\&P 500 (puntos, aprox.)', fontsize=10)
    ax.set_title('S\\&P 500: 2007–2009\n(Crisis financiera global)', fontweight='bold', fontsize=11)
    ax.set_ylim(600, 1700)

    # Right: returns distribution (fat tails)
    np.random.seed(42)
    normal_returns = np.random.normal(0, 1, 5000)
    real_ret = np.diff(sp) / sp[:-1] * 100

    ax2 = axes[1]
    n_bins = 40
    ax2.hist(normal_returns, bins=n_bins, density=True, alpha=0.6,
             color=PALETTE['blue'], label='Distribución normal\n(modelo lineal clásico)')
    ax2.hist(real_ret, bins=15, density=True, alpha=0.7,
             color=PALETTE['red'], label='Retornos reales S\\&P 500\n(colas gordas)')
    ax2.set_xlabel('Retorno mensual (\\%)', fontsize=10)
    ax2.set_ylabel('Densidad', fontsize=10)
    ax2.set_title('Cola gruesa vs. Distribución Normal\n(por qué los modelos lineales fallaron en 2008)',
                  fontweight='bold', fontsize=11)
    ax2.legend(fontsize=8)

    fig.suptitle('Mercados financieros como sistemas caóticos', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/sp500_2008.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ sp500_2008.pdf")


# ─────────────────────────────────────────────
# 5. VIX — termómetro del caos
# ─────────────────────────────────────────────
def fig_vix():
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)

    # VIX monthly approximation 2007–2009 (crisis financiera)
    months_08 = np.arange(0, 36)
    vix_08 = np.array([
        # 2007
        11, 11, 14, 13, 13, 16, 24, 30, 21, 17, 25, 22,
        # 2008
        22, 24, 26, 21, 19, 23, 24, 22, 30, 46, 59, 80,
        # 2009
        46, 49, 48, 41, 35, 30, 28, 25, 26, 27, 22, 20,
    ])
    sp_08 = np.array([
        1438, 1407, 1421, 1482, 1531, 1503,
        1455, 1474, 1527, 1550, 1481, 1468,
        1379, 1330, 1322, 1385, 1400, 1280,
        1267, 1283, 1166, 1099, 896,  903,
        825,  735,  797,  872,  919,  919,
        879,  1010, 1057, 1098, 1036, 1115,
    ])

    ax = axes[0]
    ax2_twin = ax.twinx()
    l1, = ax.plot(months_08, vix_08, color=PALETTE['red'], lw=2, label='VIX (miedo/caos)')
    l2, = ax2_twin.plot(months_08, sp_08, color=PALETTE['blue'], lw=2, ls='--', label='S\\&P 500')
    ax.fill_between(months_08, vix_08, alpha=0.2, color=PALETTE['red'])
    ax.axhline(30, color='orange', ls=':', lw=1.5, label='VIX=30 (umbral de alerta)')
    ax.set_xticks(range(0, 36, 6))
    ax.set_xticklabels(['Ene 07', 'Jul 07', 'Ene 08', 'Jul 08', 'Ene 09', 'Jul 09'], fontsize=8)
    ax.set_ylabel('VIX (índice de volatilidad)', color=PALETTE['red'], fontsize=10)
    ax2_twin.set_ylabel('S\\&P 500 (pts, aprox.)', color=PALETTE['blue'], fontsize=10)
    ax.set_title('VIX vs. S\\&P 500 durante la Crisis 2008\n(VIX: "el termómetro del caos del mercado")',
                 fontweight='bold', fontsize=11)
    lines = [l1, l2]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc='upper left')
    ax.annotate('Máximo VIX = 80\n(Oct 2008)', xy=(22, 80), xytext=(25, 75),
                fontsize=8, color=PALETTE['red'],
                arrowprops=dict(arrowstyle='->', color=PALETTE['red']))

    # VIX during COVID (Jan 2020 – Dec 2021)
    months_covid = np.arange(0, 24)
    vix_covid = np.array([
        13, 14, 14, 40, 82, 35, 27, 25, 28, 30, 27, 24,
        24, 24, 19, 18, 17, 17, 18, 22, 17, 17, 17, 16,
    ])
    ax_c = axes[1]
    ax_c.plot(months_covid, vix_covid, color=PALETTE['orange'], lw=2, label='VIX COVID')
    ax_c.fill_between(months_covid, vix_covid, alpha=0.2, color=PALETTE['orange'])
    ax_c.axhline(30, color=PALETTE['red'], ls=':', lw=1.5, label='VIX=30 (zona de caos)')
    ax_c.annotate('VIX = 82\n(Mar 2020)', xy=(3, 82), xytext=(6, 78),
                  fontsize=8, color=PALETTE['orange'],
                  arrowprops=dict(arrowstyle='->', color=PALETTE['orange']))
    ax_c.set_xticks(range(0, 24, 2))
    ax_c.set_xticklabels(['Ene 20', 'Mar', 'May', 'Jul', 'Sep', 'Nov',
                           'Ene 21', 'Mar', 'May', 'Jul', 'Sep', 'Nov'], fontsize=7.5, rotation=30)
    ax_c.set_ylabel('VIX', fontsize=10)
    ax_c.set_title('VIX durante COVID-19 (2020–2021)', fontweight='bold', fontsize=11)
    ax_c.legend(fontsize=8)

    fig.suptitle('VIX: el parámetro $r$ del mercado financiero', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/vix.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ vix.pdf")


# ─────────────────────────────────────────────
# 6. NEURAL NETWORK — diagrama de ciclo
# ─────────────────────────────────────────────
def fig_nn_cycle():
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    nodes = {
        'datos':  (2,   6),
        'red':    (7,   6),
        'error':  (7.5, 3),
        'ajuste': (2,   3),
    }
    colors_n = {
        'datos':  PALETTE['blue'],
        'red':    PALETTE['purple'],
        'error':  PALETTE['red'],
        'ajuste': PALETTE['green'],
    }
    labels = {
        'datos':  'DATOS\n(entrada)',
        'red':    'RED NEURONAL\n(iteración $n$)',
        'error':  'FUNCIÓN\nDE ERROR\n$E_n$',
        'ajuste': 'AJUSTE DE\nPARÁMETROS\n(descenso del gradiente)',
    }
    radius = 0.9
    for key, (x, y) in nodes.items():
        circ = Circle((x, y), radius, color=colors_n[key], zorder=3, alpha=0.9)
        ax.add_patch(circ)
        ax.text(x, y, labels[key], ha='center', va='center', fontsize=8.5,
                fontweight='bold', color='white', zorder=4)

    # Arrows connecting nodes
    arrow_pairs = [
        ('datos', 'red'),
        ('red', 'error'),
        ('error', 'ajuste'),
        ('ajuste', 'datos'),
    ]
    arrow_labels = [
        'predicción $\\hat{y}$',
        '$E_n = \\|y - \\hat{y}\\|^2$',
        '$\\Delta w = -\\eta \\nabla E$',
        'nueva iteración',
    ]
    offsets = [(0, 0.3), (-0.3, 0), (0, 0.3), (0.3, 0)]
    for (src, dst), lbl, off in zip(arrow_pairs, arrow_labels, offsets):
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]
        dx, dy = x2-x1, y2-y1
        length = np.sqrt(dx**2+dy**2)
        ux, uy = dx/length, dy/length
        xs, ys = x1 + ux*radius*1.05, y1 + uy*radius*1.05
        xe, ye = x2 - ux*radius*1.05, y2 - uy*radius*1.05
        ax.annotate('', xy=(xe, ye), xytext=(xs, ys),
                    arrowprops=dict(arrowstyle='->', color='black', lw=2))
        mx, my = (xs+xe)/2 + off[0], (ys+ye)/2 + off[1]
        ax.text(mx, my, lbl, ha='center', va='center', fontsize=8, color='black',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='gray', alpha=0.8))

    # Epoch counter annotation
    ax.text(4.7, 8.0, 'Cada vuelta completa = 1 Época (epoch)', ha='center', va='top',
            fontsize=11, fontweight='bold', color=PALETTE['purple'])
    ax.annotate('', xy=(5.5, 4.5), xytext=(4.5, 4.5),
                arrowprops=dict(arrowstyle='<->', color=PALETTE['purple'], lw=2))

    # Convergence note
    ax.text(4.7, 1.2, '¿Cuándo para? Cuando $E_n \\approx 0$ — el sistema converge a un punto fijo',
            ha='center', va='center', fontsize=9, color=PALETTE['gray'],
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', edgecolor=PALETTE['gray']))

    ax.set_title('Red neuronal como sistema dinámico discreto\n'
                 'Cada época = una iteración del mapa $\\mathbf{w}_{n+1} = f(\\mathbf{w}_n)$',
                 fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/nn_cycle.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ nn_cycle.pdf")


# ─────────────────────────────────────────────
# 7. LEARNING RATE — tres curvas de entrenamiento
# ─────────────────────────────────────────────
def fig_learning_rates():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    epochs = np.arange(1, 101)

    configs = [
        ('Muy pequeño\n($\\eta = 0.0001$)', PALETTE['blue'],
         lambda e: 1.0 * np.exp(-0.01 * e) + 0.6 * (1 - np.exp(-0.005*e)) * 0.0),
        ('Óptimo\n($\\eta = 0.01$)',   PALETTE['green'],
         lambda e: 1.0 * np.exp(-0.08 * e) + 0.01),
        ('Muy grande\n($\\eta = 0.5$)', PALETTE['red'],
         lambda e: None),  # handled separately
    ]

    # Slow convergence
    np.random.seed(1)
    loss_slow = 1.0 * np.exp(-0.012 * epochs) + np.random.normal(0, 0.005, 100) + 0.6
    loss_slow = np.clip(loss_slow, 0, None)

    # Optimal
    loss_opt  = 1.0 * np.exp(-0.09 * epochs) + 0.01 + np.random.normal(0, 0.003, 100)
    loss_opt  = np.clip(loss_opt, 0, None)

    # Diverging: bounces around
    loss_div  = np.zeros(100)
    loss_div[0] = 1.0
    for i in range(1, 100):
        loss_div[i] = loss_div[i-1] * 1.15 + np.random.normal(0, 0.15) if i < 30 else \
                      (loss_div[i-1] * 0.95 + np.random.normal(0, 0.3))
    loss_div = np.abs(loss_div)

    data = [
        ('Muy pequeño\n($\\eta = 0.0001$)', PALETTE['blue'], loss_slow,
         'Converge, pero lento\n(muchas épocas necesarias)'),
        ('Óptimo\n($\\eta = 0.01$)',        PALETTE['green'], loss_opt,
         'Converge rápido\ny suavemente'),
        ('Muy grande\n($\\eta = 0.5$)',     PALETTE['red'],   loss_div,
         'Diverge o oscila:\nel sistema explota'),
    ]

    for ax, (title, color, loss, note) in zip(axes, data):
        ax.plot(epochs, loss, color=color, lw=2)
        ax.fill_between(epochs, loss, alpha=0.15, color=color)
        ax.set_title(title, fontweight='bold', fontsize=11, color=color)
        ax.set_xlabel('Época', fontsize=9)
        ax.set_ylabel('Error (pérdida)', fontsize=9)
        ax.set_ylim(bottom=0)
        ax.text(0.98, 0.95, note, transform=ax.transAxes,
                ha='right', va='top', fontsize=8, color=color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, alpha=0.8))

    fig.suptitle('El learning rate $\\eta$ es el parámetro crítico del entrenamiento\n'
                 '(análogo al parámetro $r$ en el mapa logístico)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/learning_rates.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ learning_rates.pdf")


# ─────────────────────────────────────────────
# 8. NEURAL NETWORK CODE + OUTPUT (combinado)
# ─────────────────────────────────────────────
def fig_nn_code_output():
    """One figure: left=code listing, right=loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: code block rendered as text
    ax_code = axes[0]
    ax_code.axis('off')
    ax_code.set_facecolor('#1e1e2e')
    fig.patch.set_facecolor('white')

    code = (
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n\n"
        "def sigmoid(z): return 1/(1+np.exp(-z))\n\n"
        "def train(lr, epochs=120):\n"
        "    X = np.random.randn(50, 2)\n"
        "    y = (X[:,0] + X[:,1] > 0).astype(float)\n"
        "    w = np.zeros(2); b = 0.0\n"
        "    losses = []\n"
        "    for _ in range(epochs):\n"
        "        yhat = sigmoid(X @ w + b)\n"
        "        loss = -np.mean(\n"
        "            y*np.log(yhat+1e-9)\n"
        "            + (1-y)*np.log(1-yhat+1e-9))\n"
        "        losses.append(loss)\n"
        "        dw = X.T @ (yhat - y) / len(y)\n"
        "        db = np.mean(yhat - y)\n"
        "        w -= lr * dw\n"
        "        b -= lr * db\n"
        "    return losses\n\n"
        "for lr in [0.001, 0.1, 2.0]:\n"
        "    plt.plot(train(lr), label=f'lr={lr}')\n"
        "plt.legend(); plt.show()"
    )
    ax_code.text(0.02, 0.98, code, transform=ax_code.transAxes,
                 fontfamily='monospace', fontsize=7.2, va='top', ha='left',
                 color='#cdd6f4',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#1e1e2e', edgecolor='#45475a'))
    ax_code.set_title('Código Python: red neuronal mínima', fontsize=11, fontweight='bold',
                       pad=8)

    # Right: actual simulation of the code output
    np.random.seed(7)
    X = np.random.randn(50, 2)
    y_true = (X[:, 0] + X[:, 1] > 0).astype(float)

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def train(lr, epochs=120):
        w = np.zeros(2); b = 0.0
        losses = []
        for _ in range(epochs):
            yhat = sigmoid(X @ w + b)
            loss = -np.mean(y_true * np.log(yhat + 1e-9) + (1 - y_true) * np.log(1 - yhat + 1e-9))
            losses.append(loss)
            dw = X.T @ (yhat - y_true) / len(y_true)
            db = np.mean(yhat - y_true)
            w -= lr * dw; b -= lr * db
        return losses

    ax_out = axes[1]
    for lr, color, lbl in [(0.001, PALETTE['blue'], 'lr=0.001 (muy pequeño)'),
                            (0.1,   PALETTE['green'], 'lr=0.1 (óptimo)'),
                            (2.0,   PALETTE['red'], 'lr=2.0 (muy grande)')]:
        losses = train(lr)
        ax_out.plot(losses, color=color, lw=2, label=lbl)
    ax_out.set_xlabel('Época', fontsize=10)
    ax_out.set_ylabel('Pérdida (loss)', fontsize=10)
    ax_out.set_title('Output del código\n(curvas de entrenamiento reales)', fontsize=11, fontweight='bold')
    ax_out.legend(fontsize=9)
    ax_out.set_ylim(bottom=0)

    fig.suptitle('De la teoría al código: sistema dinámico en Python', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/nn_code_output.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ nn_code_output.pdf")


# ─────────────────────────────────────────────
# 9. CRIPTOGRAFÍA — ElGamal y caos visual
# ─────────────────────────────────────────────
def fig_crypto_elgamal():
    """Visual que conecta el logaritmo discreto con caos dinámico."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: iteración de potencias modulares (visualización del log discreto)
    # g^k mod p para distintos k, p primo
    p = 23; g = 5
    ks = np.arange(1, p)
    vals = [pow(int(g), int(k), int(p)) for k in ks]

    ax = axes[0]
    ax.bar(ks, vals, color=PALETTE['blue'], alpha=0.8, width=0.7)
    ax.set_xlabel('Exponente $k$', fontsize=10)
    ax.set_ylabel('$g^k \\mathrm{\\ mod\\ } p$', fontsize=10)
    ax.set_title('Iteracion modular: $g^k \\mathrm{\\ mod\\ } p$\n'
                 '($g=5$, $p=23$) - el resultado parece aleatorio',
                 fontweight='bold', fontsize=11)
    ax.text(0.98, 0.95, 'Sin conocer $k$,\nreconstruir el valor\nes computacionalmente\nimpracticable\n'
                         '(Problema del\nLogaritmo Discreto)',
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#fef9c3', edgecolor=PALETTE['yellow']))

    # Right: comparison: predictable vs chaotic sequence (logistic map)
    ax2 = axes[1]
    n = 40

    # Predictable arithmetic sequence (without modular arithmetic)
    arith = (np.arange(n) * 5) % 23
    ax2.plot(arith, color=PALETTE['green'], lw=1.5, marker='o', ms=4,
             label='Secuencia aritmética\n(predecible, sin protección)', ls='--')

    # "Chaotic" crypto-like sequence: logistic map discretized
    x = 0.3141592
    chaotic = []
    for _ in range(n):
        x = 3.99 * x * (1 - x)
        chaotic.append(int(x * 256))

    ax2.plot(chaotic[:n], color=PALETTE['red'], lw=1.5, marker='s', ms=4,
             label='Secuencia caótica\n(logistic map, $r=3.99$)', alpha=0.9)

    ax2.set_xlabel('Posición en la secuencia', fontsize=10)
    ax2.set_ylabel('Valor generado', fontsize=10)
    ax2.set_title('Predecible vs. Caótico\n(principio detrás de la criptografía moderna)',
                  fontweight='bold', fontsize=11)
    ax2.legend(fontsize=8.5)

    fig.suptitle('Criptografía y Sistemas Dinámicos: el caos como escudo',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/crypto_elgamal.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ crypto_elgamal.pdf")


# ─────────────────────────────────────────────
# 10. CRIPTOGRAFÍA — Cifrado Caótico (segundo ejemplo)
# ─────────────────────────────────────────────
def fig_crypto_chaos_cipher():
    """Muestra cómo un mapa caótico cifra una imagen (concepto de stream cipher)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    np.random.seed(42)
    # Simulate a simple 32x32 "image" with a pattern (letter "A" shape)
    img = np.zeros((32, 32))
    img[5:28, 12:20] = 1     # vertical bar
    img[12:18, 5:28] = 1     # horizontal bar
    img[5:12, 5:13] = 1      # left diagonal
    img[5:12, 19:27] = 1     # right diagonal

    # Chaotic key stream from logistic map
    x = 0.6180339887  # golden ratio seed
    r = 3.9999
    keystream = np.zeros(32*32)
    for i in range(32*32):
        x = r * x * (1 - x)
        keystream[i] = x
    key_img = (keystream > 0.5).astype(float).reshape(32, 32)

    # XOR encryption
    encrypted = np.logical_xor(img.astype(bool), key_img.astype(bool)).astype(float)

    ax = axes[0]
    ax.imshow(img, cmap='Blues', interpolation='nearest')
    ax.set_title('Mensaje original\n(imagen simplificada)', fontweight='bold', fontsize=10)
    ax.axis('off')

    ax2 = axes[1]
    ax2.imshow(key_img, cmap='Oranges', interpolation='nearest')
    ax2.set_title('Clave caótica\n(generada por mapa logístico)', fontweight='bold', fontsize=10)
    ax2.axis('off')
    ax2.text(0.5, -0.05, '$x_{n+1}=3.9999 x_n(1-x_n)$', ha='center', va='top',
             fontsize=7.5, transform=ax2.transAxes, color=PALETTE['orange'])

    ax3 = axes[2]
    ax3.imshow(encrypted, cmap='Purples', interpolation='nearest')
    ax3.set_title('Mensaje cifrado\n(XOR con clave caótica)', fontweight='bold', fontsize=10)
    ax3.axis('off')

    fig.suptitle('Cifrado caótico: el mapa logístico como generador de claves\n'
                 'Sensibilidad a condición inicial = imposible reproducir la clave sin el valor exacto de $x_0$',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/crypto_chaos_cipher.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ crypto_chaos_cipher.pdf")


# ─────────────────────────────────────────────
# 11. APAGÓN 2003 — Mapa de la zona afectada
# ─────────────────────────────────────────────
def fig_blackout_map():
    """Simple polygon-based map of the 2003 Northeast Blackout area."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor('#d4e6f1')  # water color
    fig.patch.set_facecolor('white')

    # Rough outlines (lon, lat) of key regions — simplified polygons
    # Eastern North America coast and major state/province shapes (very approximate)
    land_patches = []

    # USA east coast + midwest approximate
    usa_east = np.array([
        [-90, 47], [-82, 48], [-79, 43], [-75, 45], [-71, 42],
        [-70, 41], [-74, 40], [-75, 38], [-76, 37], [-80, 35],
        [-82, 34], [-85, 30], [-90, 30], [-90, 33], [-88, 33],
        [-86, 34], [-84, 35], [-84, 38], [-82, 38], [-80, 40],
        [-78, 40], [-76, 41], [-75, 42], [-76, 43], [-77, 43],
        [-79, 43], [-82, 43], [-83, 42], [-84, 42], [-86, 41],
        [-87, 41], [-88, 42], [-88, 44], [-90, 46], [-90, 47],
    ])

    # Canada rough south border (simplified)
    canada = np.array([
        [-90, 47], [-88, 48], [-84, 46], [-79, 44], [-75, 45],
        [-72, 45], [-70, 45], [-67, 47], [-65, 44], [-66, 43],
        [-70, 42], [-71, 42], [-75, 45], [-79, 43], [-82, 43],
        [-84, 46], [-86, 47], [-88, 48], [-90, 47],
    ])

    # Draw simplified land background
    from matplotlib.patches import Polygon as MPoly
    land1 = MPoly(usa_east, closed=True, facecolor='#e8e4d9', edgecolor='#888', lw=0.8, zorder=2)
    land2 = MPoly(canada, closed=True, facecolor='#e8e4d9', edgecolor='#888', lw=0.8, zorder=2)
    ax.add_patch(land1)
    ax.add_patch(land2)

    # Affected area polygon (Northeast US + Ontario/Quebec)
    affected = np.array([
        # Northeast US and Ontario/Michigan
        [-84, 42], [-83, 42], [-82, 43], [-80, 43], [-79, 43],
        [-76, 44], [-75, 44], [-73, 44], [-71, 42], [-73, 41],
        [-75, 40], [-77, 40], [-79, 40], [-80, 40], [-81, 41],
        [-82, 42], [-83, 42], [-84, 42],
    ])
    affected_patch = MPoly(affected, closed=True,
                           facecolor='#e74c3c', edgecolor='#c0392b', lw=1.5,
                           alpha=0.65, zorder=5)
    ax.add_patch(affected_patch)

    # Great Lakes (simplified)
    lakes = [
        # Lake Superior
        [(-92, 47), (-84, 47.5), (-83.5, 46), (-92, 46)],
        # Lake Michigan
        [(-87, 46), (-85, 45.5), (-86, 42), (-88, 42), (-87.5, 45)],
        # Lake Huron
        [(-84.5, 46), (-80, 46), (-79.5, 43), (-82, 42.5), (-84, 43)],
        # Lake Erie
        [(-83, 42.5), (-79, 43.2), (-79.5, 42), (-83, 41.5)],
        # Lake Ontario
        [(-79.5, 43.8), (-76, 44), (-76.5, 43), (-79.5, 43.2)],
    ]
    for lake in lakes:
        lp = MPoly(np.array(lake), closed=True,
                   facecolor='#85c1e9', edgecolor='#5dade2', lw=0.8, alpha=0.8, zorder=3)
        ax.add_patch(lp)

    # City markers
    cities = {
        'Nueva York':  (-74.0, 40.7),
        'Toronto':     (-79.4, 43.7),
        'Detroit':     (-83.0, 42.3),
        'Cleveland':   (-81.7, 41.5),
        'Ottawa':      (-75.7, 45.4),
        'Akron\n(falla inicial)': (-81.5, 41.1),
    }
    for city, (lon, lat) in cities.items():
        color = PALETTE['red'] if 'falla' in city else 'black'
        size  = 120 if 'falla' in city else 60
        ax.scatter(lon, lat, color=color, s=size, zorder=10)
        ax.annotate(city, (lon, lat), textcoords='offset points',
                    xytext=(6, 4), fontsize=7.5, zorder=11,
                    fontweight='bold' if 'falla' in city else 'normal')

    # Legend
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor='#e74c3c', alpha=0.65, label='Zona sin electricidad\n(~55 millones de personas)'),
        Patch(facecolor='#85c1e9', alpha=0.8, label='Grandes Lagos'),
    ]
    ax.legend(handles=legend_els, loc='lower left', fontsize=9, framealpha=0.9)

    ax.set_xlim(-93, -63)
    ax.set_ylim(37, 50)
    ax.set_xlabel('Longitud', fontsize=9)
    ax.set_ylabel('Latitud', fontsize=9)
    ax.set_title('Apagón de Norteamérica — 14 de agosto de 2003\nZona afectada por el colapso en cascada',
                 fontsize=12, fontweight='bold')

    # Timestamp annotation
    ax.text(0.98, 0.98, '14 ago 2003\n16:10 h — inicio\n~18:00 h — máximo apagón',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fef3c7', edgecolor='orange'))

    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/blackout_map.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ blackout_map.pdf")


# ─────────────────────────────────────────────
# 12. APAGÓN 2003 — cascada y bifurcación
# ─────────────────────────────────────────────
def fig_blackout_cascade():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: timeline of the cascade
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 7.5)
    ax.axis('off')

    events = [
        (0.2, 7.0, '14:14 h', 'Línea Chamberlin-Harding\nse apaga (sobrecalentamiento)', PALETTE['orange']),
        (0.2, 5.8, '15:05 h', 'Línea Hanna-Juniper\nse apaga', PALETTE['orange']),
        (0.2, 4.6, '15:32 h', 'Línea Star-South Canton\nse apaga', PALETTE['orange']),
        (0.2, 3.4, '16:06 h', 'Línea Sammis-Star\nse apaga — punto crítico', PALETTE['red']),
        (0.2, 2.2, '16:08 h', 'Cascada imparable — 256 plantas\ncierran en 2 minutos', PALETTE['red']),
        (0.2, 1.0, '16:10 h', '55 millones sin electricidad\nOhio, Michigan, Nueva York, Ontario', '#7c3aed'),
    ]
    for x, y, time, desc, color in events:
        ax.scatter(0.5, y, color=color, s=120, zorder=5)
        ax.text(0.9, y+0.1, time, fontsize=9, fontweight='bold', color=color)
        ax.text(0.9, y-0.25, desc, fontsize=8, color='#333')
        if y > 1.0:
            ax.annotate('', xy=(0.5, y-1.1), xytext=(0.5, y-0.2),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

    ax.text(0.5, 7.8, 'Línea de tiempo del apagón', ha='left',
            fontsize=11, fontweight='bold')
    ax.axhline(3.4, color=PALETTE['red'], ls='--', lw=1.5, alpha=0.5)
    ax.text(7.5, 3.5, '← punto de\nbifurcación', fontsize=8.5, color=PALETTE['red'])

    # Right: bifurcation diagram analogy
    ax2 = axes[1]
    # Show a load-vs-stability curve with bifurcation point
    load = np.linspace(0, 1, 300)

    # Stable branch
    stable = 1 - 0.6 * load
    # Unstable branch (fold bifurcation)
    unstable_load = np.linspace(0.4, 1.0, 100)
    unstable = 0.6 - 0.6 * (unstable_load - 0.4) / 0.6

    ax2.plot(load[:180], stable[:180], color=PALETTE['green'], lw=2.5,
             label='Estado estable (red funciona)')
    ax2.plot(load[180:], stable[180:], color=PALETTE['red'], lw=2.5,
             ls='--', label='Estado inestable')
    ax2.axvline(load[180], color=PALETTE['red'], ls=':', lw=1.5)
    ax2.scatter([load[180]], [stable[180]], color=PALETTE['red'], s=150, zorder=10,
                label='Punto de bifurcación\n(colapso inevitable)')

    ax2.annotate('Sistema\nestable', xy=(0.2, 0.85), fontsize=9, color=PALETTE['green'])
    ax2.annotate('Cascada\nimparable', xy=(0.75, 0.35), fontsize=9, color=PALETTE['red'])

    ax2.set_xlabel('Carga en la red eléctrica (normalizada)', fontsize=10)
    ax2.set_ylabel('Estabilidad del sistema', fontsize=10)
    ax2.set_title('Analogía matemática:\nbifurcación tipo pliegue en la red eléctrica', fontweight='bold', fontsize=11)
    ax2.legend(fontsize=8, loc='upper right')

    fig.suptitle('El apagón de 2003: una bifurcación en la red eléctrica\n'
                 'Una pequeña falla en Ohio cruzó el punto crítico — la cascada fue inevitable',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/blackout_cascade.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ blackout_cascade.pdf")


# ─────────────────────────────────────────────
# RUN ALL
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import os
    os.makedirs(OUTDIR, exist_ok=True)
    print("Generando figuras...")
    fig_logistic_map()
    fig_logistic_vs_covid()
    fig_covid_r0()
    fig_sp500()
    fig_vix()
    fig_nn_cycle()
    fig_learning_rates()
    fig_nn_code_output()
    fig_crypto_elgamal()
    fig_crypto_chaos_cipher()
    fig_blackout_map()
    fig_blackout_cascade()
    print("\n✅ Todas las figuras generadas en ./figures/")
