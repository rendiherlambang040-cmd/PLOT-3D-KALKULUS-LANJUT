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
from mpl_toolkits.mplot3d import Axes3D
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
    """F(Q,t) = Q*t - k*Q^2*sqrt(t) - V0"""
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



fig = plt.figure(figsize=(10, 8.5))
ax = fig.add_subplot(111, projection='3d')
plt.subplots_adjust(bottom=0.30)

Q_RANGE = np.linspace(1.5, 8, 60)
T_RANGE = np.linspace(2, 40, 60)
Qg, Tg = np.meshgrid(Q_RANGE, T_RANGE)


def compute_all(k, V0, Q0):
    Fg = F_model(Qg, Tg, k, V0)

    Q_curve = np.linspace(1.6, 7.8, 200)
    t_curve = np.array([t_of_Q(q, k, V0) for q in Q_curve])
    mask = ~np.isnan(t_curve)
    Q_curve, t_curve = Q_curve[mask], t_curve[mask]

    t0 = t_of_Q(Q0, k, V0)
    slope0 = dtdQ(Q0, t0, k) if not np.isnan(t0) else np.nan

    dQ = np.linspace(-1.2, 1.2, 30)
    Q_tan = Q0 + dQ
    t_tan = t0 + slope0 * dQ if not np.isnan(slope0) else np.full_like(dQ, np.nan)

    return Fg, Q_curve, t_curve, Q_tan, t_tan, t0, slope0


def draw(k, V0, Q0):
    azim, elev = ax.azim, ax.elev
    ax.cla()

    Fg, Q_curve, t_curve, Q_tan, t_tan, t0, slope0 = compute_all(k, V0, Q0)

    surf = ax.plot_surface(
        Qg, Tg, Fg, cmap='viridis', alpha=0.55,
        linewidth=0, antialiased=True, rstride=2, cstride=2
    )

    ax.plot(Q_curve, t_curve, np.zeros_like(Q_curve),
            color='red', linewidth=3, label='Kurva implisit F(Q,t)=0')

    if not np.isnan(slope0):
        ax.plot(Q_tan, t_tan, np.zeros_like(Q_tan),
                color='orange', linewidth=4, linestyle='--',
                label=f'Garis singgung di Q0={Q0:.1f}, dt/dQ={slope0:.2f}')
        ax.scatter([Q0], [t0], [0], color='black', s=60, zorder=5)
        ax.text(Q0 + 0.3, t0, 6,
                f'Q0={Q0:.1f}, t0={t0:.1f}', fontsize=9)

    ax.set_xlabel('Debit air Q (liter/menit)')
    ax.set_ylabel('Durasi penyiraman t (menit)')
    ax.set_zlabel('F(Q,t) = Volume efektif - target')
    ax.set_title(
        'Permukaan F(Q,t) dan Kurva Implisit Sistem Irigasi Tetes\n'
        f'k={k:.3f}   V0={V0:.0f} L   '
        + (f'(t0={t0:.2f} menit, dt/dQ={slope0:.2f})' if not np.isnan(slope0) else '(tidak ada solusi t0 pada Q0 ini)'),
        fontsize=11
    )
    ax.legend(loc='upper left', fontsize=8)
    ax.view_init(elev=elev, azim=azim)

    info_box.set_text(
        f"t0 = {t0:.2f} menit\ndt/dQ = {slope0:.2f} menit per (L/menit)"
        if not np.isnan(slope0) else "Tidak ada t0 valid pada Q0 ini"
    )

    fig.canvas.draw_idle()


info_box = fig.text(
    0.74, 0.93, "", fontsize=11, family='monospace',
    bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='gray')
)

draw(K_INIT, V0_INIT, Q0_INIT)


ax_q0 = plt.axes([0.20, 0.16, 0.6, 0.03])
ax_k  = plt.axes([0.20, 0.11, 0.6, 0.03])
ax_v0 = plt.axes([0.20, 0.06, 0.6, 0.03])

slider_q0 = Slider(ax_q0, 'Q0 (L/menit)', 1.6, 7.5, valinit=Q0_INIT, valstep=0.1)
slider_k  = Slider(ax_k,  'k',             0.01, 0.12, valinit=K_INIT, valstep=0.005)
slider_v0 = Slider(ax_v0, 'V0 (liter)',    30, 100,   valinit=V0_INIT, valstep=1)


def on_change(val):
    draw(slider_k.val, slider_v0.val, slider_q0.val)


slider_q0.on_changed(on_change)
slider_k.on_changed(on_change)
slider_v0.on_changed(on_change)


ax_reset = plt.axes([0.84, 0.025, 0.10, 0.04])
btn_reset = Button(ax_reset, 'Reset')


def on_reset(event):
    slider_q0.reset()
    slider_k.reset()
    slider_v0.reset()

btn_reset.on_clicked(on_reset)

if __name__ == "__main__":
    print("Window matplotlib interaktif dibuka.")
    print("- Drag mouse pada area plot 3D untuk rotate.")
    print("- Scroll untuk zoom.")
    print("- Geser slider Q0 / k / V0 di bagian bawah untuk eksplorasi real-time.")
    plt.show()