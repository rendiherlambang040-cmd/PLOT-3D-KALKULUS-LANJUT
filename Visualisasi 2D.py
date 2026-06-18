import matplotlib

for _backend in ("TkAgg", "Qt5Agg", "QtAgg", "MacOSX"):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.optimize import brentq

# ============================== NILAI AWAL ===================================
K_INIT  = 0.05
V0_INIT = 60.0
Q0_INIT = 3.0
# ==============================================================================


# ------------------------------------------------------------------------
# FUNGSI MODEL
# ------------------------------------------------------------------------
def F_model(Q, t, k, V0):
    return Q * t - k * Q**2 * np.sqrt(np.maximum(t, 1e-9)) - V0


def t_of_Q(Qv, k, V0, t_hi=200):
    f = lambda tt: F_model(Qv, tt, k, V0)
    try:
        return brentq(f, 1e-3, t_hi)
    except ValueError:
        return np.nan


def dtdQ(Q, t, k):

    num = 2 * (t**1.5 - 2 * k * Q * t)
    den = Q * (k * Q - 2 * np.sqrt(t))
    return num / den



fig, ax = plt.subplots(figsize=(8.5, 7.5))
plt.subplots_adjust(bottom=0.32)

Q_FULL_RANGE = np.linspace(1.6, 7.8, 300)


def compute_all(k, V0, Q0):
    t_curve = np.array([t_of_Q(q, k, V0) for q in Q_FULL_RANGE])
    mask = ~np.isnan(t_curve)
    Q_curve, t_curve = Q_FULL_RANGE[mask], t_curve[mask]

    t0 = t_of_Q(Q0, k, V0)
    slope0 = dtdQ(Q0, t0, k) if not np.isnan(t0) else np.nan

    dQ = np.linspace(-1.5, 1.5, 50)
    Q_tan = Q0 + dQ
    t_tan = t0 + slope0 * dQ if not np.isnan(slope0) else np.full_like(dQ, np.nan)

    return Q_curve, t_curve, Q_tan, t_tan, t0, slope0


def draw(k, V0, Q0):
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    had_data = ax.has_data()
    ax.cla()

    Q_curve, t_curve, Q_tan, t_tan, t0, slope0 = compute_all(k, V0, Q0)

    ax.plot(Q_curve, t_curve, color='red', linewidth=2.5,
            label=r'Kurva implisit $F(Q,t)=0$')

    if not np.isnan(slope0):
        ax.plot(Q_tan, t_tan, color='orange', linestyle='--', linewidth=2.2,
                label=fr'Garis singgung: $dt/dQ \approx {slope0:.2f}$ menit/(L/menit)')

        ax.scatter([Q0], [t0], color='black', zorder=5, s=55)
        ax.annotate(f'  ({Q0:.1f}, {t0:.1f})', (Q0, t0), fontsize=10)

        ax.plot([Q0, Q0], [0, t0], color='gray', linewidth=0.8, linestyle=':', alpha=0.6)
        ax.plot([0, Q0], [t0, t0], color='gray', linewidth=0.8, linestyle=':', alpha=0.6)

    ax.set_xlabel('Debit air Q (liter/menit)')
    ax.set_ylabel('Durasi penyiraman t (menit)')
    ax.set_title(
        'Proyeksi 2D: Hubungan Debit (Q) dan Durasi (t)\n'
        f'untuk Volume Air Efektif Target Konstan  (k={k:.3f}, V0={V0:.0f} L)'
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='upper right')

    if had_data:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    else:
        ax.set_xlim(1, 8.5)
        ax.set_ylim(0, 42)

    info_box.set_text(
        f"t0 = {t0:.2f} menit\ndt/dQ = {slope0:.2f} menit per (L/menit)"
        if not np.isnan(slope0) else "Tidak ada t0 valid pada Q0 ini"
    )

    fig.canvas.draw_idle()


info_box = fig.text(
    0.68, 0.93, "", fontsize=11, family='monospace',
    bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='gray')
)

draw(K_INIT, V0_INIT, Q0_INIT)
ax.set_xlim(1, 8.5)
ax.set_ylim(0, 42)

# ------------------------------------------------------------------------
# SLIDER: Q0, k, V0
# ------------------------------------------------------------------------
ax_q0 = plt.axes([0.20, 0.18, 0.6, 0.03])
ax_k  = plt.axes([0.20, 0.13, 0.6, 0.03])
ax_v0 = plt.axes([0.20, 0.08, 0.6, 0.03])

slider_q0 = Slider(ax_q0, 'Q0 (L/menit)', 1.6, 7.5, valinit=Q0_INIT, valstep=0.1)
slider_k  = Slider(ax_k,  'k',             0.01, 0.12, valinit=K_INIT, valstep=0.005)
slider_v0 = Slider(ax_v0, 'V0 (liter)',    30, 100,   valinit=V0_INIT, valstep=1)


def on_change(val):
    draw(slider_k.val, slider_v0.val, slider_q0.val)


slider_q0.on_changed(on_change)
slider_k.on_changed(on_change)
slider_v0.on_changed(on_change)


ax_reset = plt.axes([0.82, 0.02, 0.12, 0.045])
btn_reset = Button(ax_reset, 'Reset')


def on_reset(event):
    slider_q0.reset()
    slider_k.reset()
    slider_v0.reset()


btn_reset.on_clicked(on_reset)


if __name__ == "__main__":
    print("Window matplotlib 2D interaktif dibuka.")
    print("- Geser slider Q0 / k / V0 di bagian bawah untuk eksplorasi real-time.")
    print("- Gunakan toolbar (ikon kaca pembesar/tangan) untuk zoom/pan kurva.")
    print("- Klik tombol 'Reset' untuk kembali ke nilai awal.")
    plt.show()